"""Independent transport fixtures; no trained models required."""
import struct
import numpy as np
import pytest
from parity_protocol import (ProtocolError, make_header, encode_numerical,
                             encode_sequences, decode_response)


@pytest.mark.parametrize('i', range(1, 11))
def test_header(i):
    assert make_header(f'E{i:02d}', 9579) == struct.pack(
        '<8sBBHI', b'AIVPAR01', i, (i-1)//3, 0, 9579)


@pytest.mark.parametrize('rows', [0, -1, 10001, True, 1.5])
def test_bad_count(rows):
    with pytest.raises(ProtocolError):
        make_header('E01', rows)


@pytest.mark.parametrize('eid,width', [('E01',11), ('E04',11), ('E07',22)])
def test_features(eid,width):
    x = np.arange(width, dtype=np.float64)[None,:]/width
    assert encode_numerical(eid,x) == make_header(eid,1)+struct.pack(
        '<'+'d'*width,*x[0])


@pytest.mark.parametrize('bad', [-1., 2., np.nan, np.inf])
def test_bad_features(bad):
    with pytest.raises(ProtocolError):
        encode_numerical('E01', np.full((1,11),bad))


def test_sequence():
    a = np.ones((2,1024),dtype=np.uint8)
    b = np.zeros_like(a)
    ma = np.ones((2,1022),dtype=np.bool_)
    ma[0,510:512] = False
    mb = np.zeros_like(ma)
    ca = np.array([2048,1024], dtype=np.uint32)
    cb = np.array([0,0], dtype=np.uint32)
    expected = make_header('E10',2)
    for i in range(2):
        expected += struct.pack('<II',ca[i],cb[i])+a[i].tobytes()+b[i].tobytes()+ma[i].tobytes()+mb[i].tobytes()
    assert encode_sequences(a,b,ma,mb,ca,cb)==expected


@pytest.mark.parametrize('count', [-1,65537,1.5])
def test_bad_sequence_count(count):
    a=np.zeros((1,1024),dtype=np.uint8)
    m=np.zeros((1,1022),dtype=np.bool_)
    with pytest.raises(ProtocolError):
        encode_sequences(a,a,m,m,[count],[0])


def fixture(logit=0.,score=.5,label=1):
    return struct.pack('<8sBBHIddB',b'AIVRES01',1,0,0,1,logit,score,label)


def test_response():
    r=decode_response(fixture(),'E01',1,.5)
    assert r.dtype.itemsize==17 and r['label'][0]==1


@pytest.mark.parametrize('logit,score,label', [(np.nan,.5,1),(0.,np.nan,1),(0.,-1.,0),(0.,2.,1),(0.,.5,0),(0.,.5,2)])
def test_bad_response(logit,score,label):
    with pytest.raises(ProtocolError):
        decode_response(fixture(logit,score,label),'E01',1,.5)


def test_truncated_or_trailing():
    r=fixture()
    for b in [r[:i] for i in range(len(r))]+[r+b'\0']:
        with pytest.raises(ProtocolError):
            decode_response(b,'E01',1,.5)


def test_wrong_experiment():
    with pytest.raises(ProtocolError):
        decode_response(fixture(),'E04',1,.5)
