use crate::{Activation, DenseLayer, FeedForward, Tensor, Loss, BackpropEngine, optimizer::{Adam, Optimizer}};

/// A neural-network-based agent that makes decisions based on observations.
///
/// The agent observes an environment state (encoded as a tensor) and outputs
/// an action decision via a learned policy network.
#[derive(Debug, Clone)]
pub struct NeuralAgent {
    pub policy_net: FeedForward,
    pub action_labels: Vec<String>,
}

impl NeuralAgent {
    /// Create a new agent with given observation size and action space.
    pub fn new(obs_size: usize, hidden_size: usize, actions: Vec<String>) -> Self {
        let l1 = DenseLayer::new(obs_size, hidden_size, Activation::ReLU);
        let l2 = DenseLayer::new(hidden_size, actions.len(), Activation::Softmax);
        NeuralAgent {
            policy_net: FeedForward::new(vec![l1, l2]),
            action_labels: actions,
        }
    }

    /// Observe a state and return the chosen action index.
    pub fn act(&mut self, observation: &Tensor) -> usize {
        let probs = self.policy_net.forward(observation, false);
        let mut best_idx = 0;
        let mut best_val = f64::NEG_INFINITY;
        for j in 0..probs.cols() {
            if probs.data[(0, j)] > best_val {
                best_val = probs.data[(0, j)];
                best_idx = j;
            }
        }
        best_idx
    }

    /// Get the action label for a given index.
    pub fn action_label(&self, idx: usize) -> &str {
        &self.action_labels[idx]
    }

    /// Get probability distribution over actions.
    pub fn action_probs(&mut self, observation: &Tensor) -> Vec<f64> {
        let probs = self.policy_net.forward(observation, false);
        (0..probs.cols()).map(|j| probs.data[(0, j)]).collect()
    }

    /// Train on a single (observation, target_action) pair using cross-entropy.
    /// Returns the loss.
    pub fn train_step(&mut self, obs: &Tensor, target_action: usize, lr: f64) -> f64 {
        let num_actions = self.action_labels.len();
        let mut target_data = vec![0.0; num_actions];
        target_data[target_action] = 1.0;
        let target = Tensor::new(1, num_actions, target_data);

        let (loss, wg, bg) = BackpropEngine::compute_gradients(
            &mut self.policy_net, obs, &target, Loss::CrossEntropy,
        );

        let mut opt = Adam::new(lr);
        opt.step(&mut self.policy_net, &wg, &bg);

        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_act_shape() {
        let mut agent = NeuralAgent::new(4, 8, vec!["left".into(), "right".into(), "up".into()]);
        let obs = Tensor::new(1, 4, vec![0.1, 0.2, -0.1, 0.5]);
        let action = agent.act(&obs);
        assert!(action < 3);
    }

    #[test]
    fn test_agent_action_probs() {
        let mut agent = NeuralAgent::new(3, 4, vec!["a".into(), "b".into()]);
        let obs = Tensor::new(1, 3, vec![1.0, 0.0, -1.0]);
        let probs = agent.action_probs(&obs);
        assert_eq!(probs.len(), 2);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_agent_train_reduces_loss() {
        let mut agent = NeuralAgent::new(2, 8, vec!["a".into(), "b".into()]);
        let obs = Tensor::new(1, 2, vec![1.0, 0.0]);

        let loss_before = agent.train_step(&obs, 0, 0.01);
        for _ in 0..50 {
            agent.train_step(&obs, 0, 0.01);
        }

        // Forward pass to get current loss
        let probs = agent.policy_net.forward(&obs, false);
        let target = Tensor::new(1, 2, vec![1.0, 0.0]);
        let loss_after = Loss::CrossEntropy.compute(&probs, &target);

        assert!(loss_after < loss_before, "Training should reduce loss");
    }

    #[test]
    fn test_agent_action_label() {
        let agent = NeuralAgent::new(2, 4, vec!["jump".into(), "run".into()]);
        assert_eq!(agent.action_label(0), "jump");
        assert_eq!(agent.action_label(1), "run");
    }
}
