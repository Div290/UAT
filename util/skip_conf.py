import numpy as np
import torch

from transformers import AutoConfig




class UCB1:
    def __init__(self, arms):
        """
        Initialize UCB1 with custom arm identifiers.

        Parameters:
        - arms (list): List of arm names/IDs (can be strings, numbers, etc.)
        """
        self.arms = arms
        self.n_arms = len(arms)
        self.arm_to_index = {arm: idx for idx, arm in enumerate(arms)}
        self.index_to_arm = {idx: arm for idx, arm in enumerate(arms)}

        self.counts = np.zeros(self.n_arms)     # Number of times each arm was pulled
        self.values = np.zeros(self.n_arms)     # Empirical mean rewards
        self.total_steps = 0

    def select_arm(self):
        """
        Select an arm using the UCB1 strategy.

        Returns:
        - arm: The selected arm's name/ID.
        """
        self.total_steps += 1
        ucb_values = np.zeros(self.n_arms)

        for i in range(self.n_arms):
            if self.counts[i] == 0:
                return self.index_to_arm[i]  # Pull each arm at least once
            average_reward = self.values[i]
            confidence = np.sqrt((2 * np.log(self.total_steps)) / self.counts[i])
            ucb_values[i] = average_reward + confidence

        selected_index = np.argmax(ucb_values)
        return self.index_to_arm[selected_index]

    def update(self, arm, reward):
        """
        Update internal statistics after receiving a reward for an arm.

        Parameters:
        - arm: The name/ID of the arm that was selected.
        - reward (float): The reward received (e.g., 0 or 1).
        """
        index = self.arm_to_index[arm]
        self.counts[index] += 1
        n = self.counts[index]
        value = self.values[index]
        self.values[index] += (reward - value) / n

thresholds = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

ucb = UCB1(thresholds)

def softmax_confidence(''
    logits: torch.Tensor = None,
    hidden_states: torch.Tensor = None,
    classifier: torch.nn.Linear = None,
):
    assert logits is not None
    probs = torch.softmax(logits, dim=-1)
    top_2 = torch.topk(probs, dim=-1, k=2)[0]

    return (top_2[..., 0] - top_2[..., 1]).squeeze()


def meta_confidence(
    logits: torch.Tensor = None,
    hidden_states: torch.Tensor = None,
    classifier: torch.nn.Linear = None,
):
    assert hidden_states is not None
    assert classifier is not None
    
    preds = classifier(hidden_states)
    probs = torch.softmax(preds, dim=-1)
    return probs[..., 1].squeeze()


def get_confidence_class(key):

    _conf_class_map = {
        'softmax': softmax_confidence,
        'meta': meta_confidence,
    }

    if key in _conf_class_map:
        return _conf_class_map[key]
    else:
        raise ValueError('Invalid confidence measure: {}'.format(key))


def get_skip_mask(
    logits: torch.Tensor = None,
    hidden_states: torch.Tensor = None,
    classifier: torch.nn.Linear = None,
    exit_val: int = None,
    config: AutoConfig = None,
    pos_time: int = 1,
    adapt_threshold: float = None,
    return_conf=False,
):
    assert config.exit_conf_type is not None or config.shallow2deep_conf_type is not None

    if config.exit_conf_type is not None:
        key = config.exit_conf_type
    #     if config.exit_position_temp is not None:
    #         # decays the confidence threshold with decoding time stp.        
    #         correct_by_pos = lambda i: config.exit_conf_threshold * np.exp(
    #             - config.exit_position_temp * i / config.max_answer_length
    #         ) / 10 + 9 * config.exit_conf_threshold / 10
    #         threshold = correct_by_pos(pos_time)
    #     else:
    #         threshold = config.exit_conf_threshold
    # elif config.shallow2deep_conf_type is not None:
    #     key = config.shallow2deep_conf_type
    #     threshold = config.shallow2deep_conf_threshold if adapt_threshold is None else adapt_threshold
    arm = ucb.select_arm()
    threshold = thresholds[arm]
    
    

    conf_measure = get_confidence_class(key=key)    
    conf = conf_measure(
        logits=logits, 
        hidden_states=hidden_states, 
        classifier=classifier,
    )
    mask = torch.where(conf <= threshold, 0., 1.).bool()
    reward = conf - 0.001*exit_val
    ucb.update(threshold, reward)
    # rewards.append(reward)
    
    if not return_conf:
        return mask.item()  # False (0) and True (1) denote keep and exit
    else:
        return mask.item(), conf.item()