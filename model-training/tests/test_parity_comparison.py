import numpy as np
from parity_comparison import compare
from parity_protocol import RESPONSE_DTYPE


def test_exact_agreement():
    native=np.array([(0.,.5,1)],dtype=RESPONSE_DTYPE)
    assert compare(native,np.array([0.]),np.array([.5]),np.array([.5]),.5,1e-8)['passed']


def test_logit_failure_even_with_saturated_scores():
    native=np.array([(100.,1.,1)],dtype=RESPONSE_DTYPE)
    result=compare(native,np.array([101.]),np.array([1.]),np.array([1.]),.5,1e-8)
    assert not result['passed'] and result['errors']['logit']['outside_tolerance']==1


def test_historical_class_failure_inside_tolerance():
    native=np.array([(0.,.5,1)],dtype=RESPONSE_DTYPE)
    result=compare(native,np.array([0.]),np.array([.5]),np.array([.5-1e-10]),.5,1e-8)
    assert not result['passed'] and result['historical_class_mismatches']==1


def test_historical_score_failure():
    native=np.array([(0.,.5,1)],dtype=RESPONSE_DTYPE)
    result=compare(native,np.array([0.]),np.array([.5]),np.array([.6]),.5,1e-8)
    assert not result['passed'] and result['failing_row_indices']==[0]
