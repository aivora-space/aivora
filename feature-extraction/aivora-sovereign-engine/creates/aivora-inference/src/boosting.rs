use crate::InferenceError;
use crate::format::Reader;

const LEAF: i16 = -1;
const NO_CHILD: u16 = u16::MAX;

struct Node {
    feature: i16,
    left: u16,
    right: u16,
    threshold: f64,
    value: f64,
}

struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn read(
        reader: &mut Reader<'_>,
        inputs: usize,
    ) -> Result<Self, InferenceError> {
        let count = usize::from(reader.u16()?);

        if !(1..=31).contains(&count) {
            return Err(InferenceError::InvalidArtifact);
        }

        let mut nodes = Vec::with_capacity(count);
        let mut parents = vec![0usize; count];
        let mut depths = vec![0usize; count];

        for index in 0..count {
            let feature = reader.i16()?;
            let left = reader.u16()?;
            let right = reader.u16()?;
            let reserved = reader.u16()?;
            let threshold = reader.f64()?;
            let value = reader.f64()?;

            if reserved != 0 {
                return Err(InferenceError::InvalidArtifact);
            }

            if feature == LEAF {
                if left != NO_CHILD || right != NO_CHILD {
                    return Err(InferenceError::InvalidArtifact);
                }
            } else {
                if feature < 0 || feature as usize >= inputs || left == right {
                    return Err(InferenceError::InvalidArtifact);
                }

                for child in [left, right] {
                    let child = usize::from(child);

                    if child <= index || child >= count {
                        return Err(InferenceError::InvalidArtifact);
                    }

                    parents[child] += 1;
                    depths[child] = depths[index] + 1;

                    if parents[child] != 1 || depths[child] > 4 {
                        return Err(InferenceError::InvalidArtifact);
                    }
                }
            }

            nodes.push(Node {
                feature,
                left,
                right,
                threshold,
                value,
            });
        }

        if parents[0] != 0 || parents[1..].iter().any(|&count| count != 1) {
            return Err(InferenceError::InvalidArtifact);
        }

        Ok(Self { nodes })
    }

    fn forward(&self, input: &[f64]) -> f64 {
        let mut index = 0usize;

        loop {
            let node = &self.nodes[index];

            if node.feature == LEAF {
                return node.value;
            }

            let value = f64::from(input[node.feature as usize] as f32);

            index = if value <= node.threshold {
                usize::from(node.left)
            } else {
                usize::from(node.right)
            };
        }
    }
}

pub(crate) struct Boosting {
    initial: f64,
    learning_rate: f64,
    trees: Vec<Tree>,
}

impl Boosting {
    pub(crate) fn read(
        reader: &mut Reader<'_>,
        inputs: usize,
    ) -> Result<Self, InferenceError> {
        let initial = reader.f64()?;
        let learning_rate = reader.f64()?;
        let count = usize::from(reader.u16()?);

        if !(1..=128).contains(&count)
            || !(0.0..=1.0).contains(&learning_rate)
            || learning_rate == 0.0
        {
            return Err(InferenceError::InvalidArtifact);
        }

        let trees = (0..count)
            .map(|_| Tree::read(reader, inputs))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            initial,
            learning_rate,
            trees,
        })
    }

    pub(crate) fn forward(&self, input: &[f64]) -> f64 {
        self.trees.iter().fold(self.initial, |sum, tree| {
            sum + self.learning_rate * tree.forward(input)
        })
    }
}
