import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

class EnsembleMethod:
    """Ensemble methods for combining multiple predictions"""
    
    @staticmethod
    def weighted_average(predictions, weights=None):
        """Weighted average of predictions"""
        if weights is None:
            weights = torch.ones(len(predictions)) / len(predictions)
        
        weighted_pred = torch.zeros_like(predictions[0])
        for pred, weight in zip(predictions, weights):
            weighted_pred += weight * pred
        return weighted_pred
    
    @staticmethod
    def majority_vote(predictions):
        """Majority voting for discrete predictions"""
        stacked = torch.stack(predictions, dim=0)
        mode_result = torch.mode(stacked, dim=0)
        return mode_result.values
    
    @staticmethod
    def uncertainty_weighted(predictions, uncertainties):
        """Weight predictions by inverse uncertainty"""
        inv_uncertainties = 1.0 / (uncertainties + 1e-8)
        weights = inv_uncertainties / inv_uncertainties.sum()
        return EnsembleMethod.weighted_average(predictions, weights)

class UncertaintyQuantification:
    """Methods for quantifying prediction uncertainty"""
    
    @staticmethod
    def entropy_uncertainty(logits):
        """Compute uncertainty as entropy of predictions"""
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        return entropy
    
    @staticmethod
    def variance_uncertainty(predictions):
        """Compute uncertainty as variance across predictions"""
        if len(predictions) < 2:
            return torch.zeros_like(predictions[0])
        
        stacked = torch.stack(predictions, dim=0)
        variance = torch.var(stacked, dim=0)
        return torch.mean(variance, dim=-1)  # Average across channels
    
    @staticmethod
    def confidence_interval(predictions, confidence=0.95):
        """Compute confidence intervals for predictions"""
        if len(predictions) < 2:
            return predictions[0], predictions[0]
        
        stacked = torch.stack(predictions, dim=0)
        alpha = 1 - confidence
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        
        lower = torch.quantile(stacked, lower_q, dim=0)
        upper = torch.quantile(stacked, upper_q, dim=0)
        return lower, upper

class Logger:
    """
    This class contains functionalities relating to the recording of model outputs, postprocessing,
    selection of most frequently sampled/highest scoring solutions, accuracy computations, and more.
    Enhanced with ensemble methods and uncertainty quantification.
    """
    ema_decay = 0.97

    def __init__(self, task):
        self.task = task
        self.KL_curves = {}
        self.total_KL_curve = []
        self.reconstruction_error_curve = []
        self.loss_curve = []

        n_test, n_colors, n_x, n_y = task.n_test, task.n_colors, task.n_x, task.n_y
        shape = (n_test, n_colors + 1, n_x, n_y)

        self.current_logits = torch.zeros(shape)
        self.current_x_mask = torch.zeros((n_test, n_x))
        self.current_y_mask = torch.zeros((n_test, n_y))

        self.ema_logits = torch.zeros(shape)
        self.ema_x_mask = torch.zeros((n_test, n_x))
        self.ema_y_mask = torch.zeros((n_test, n_y))

        # Enhanced solution tracking
        self.solution_hashes_count = {}
        self.solution_most_frequent = None
        self.solution_second_most_frequent = None
        self.solution_third_most_frequent = None  # Add third option
        
        # Ensemble tracking
        self.prediction_history = []  # Store recent predictions for ensemble
        self.uncertainty_history = []
        self.max_history_length = 10  # Keep last 10 predictions

        self.solution_contributions_log = []
        self.solution_picks_history = []

    def log(self, train_step, logits, x_mask, y_mask, KL_amounts, KL_names, total_KL, reconstruction_error, loss):
        """Logs training progress and tracks solutions from one forward pass."""
        if train_step == 0:
            self.KL_curves = {KL_name: [] for KL_name in KL_names}

        for KL_amount, KL_name in zip(KL_amounts, KL_names):
            self.KL_curves[KL_name].append(float(KL_amount.detach().sum().cpu().numpy()))

        self.total_KL_curve.append(float(total_KL.detach().cpu().numpy()))
        self.reconstruction_error_curve.append(float(reconstruction_error.detach().cpu().numpy()))
        self.loss_curve.append(float(loss.detach().cpu().numpy()))

        self._track_solution(train_step, logits.detach(), x_mask.detach(), y_mask.detach())

    def _track_solution(self, train_step, logits, x_mask, y_mask):
        """Enhanced solution tracking with ensemble methods and uncertainty quantification"""
        self.current_logits = logits[self.task.n_train:, :, :, :, 1]  # example, color, x, y
        self.current_x_mask = x_mask[self.task.n_train:, :, 1]  # example, x
        self.current_y_mask = y_mask[self.task.n_train:, :, 1]  # example, y

        # Update EMA
        self.ema_logits = self.ema_decay * self.ema_logits + (1 - self.ema_decay) * self.current_logits
        self.ema_x_mask = self.ema_decay * self.ema_x_mask + (1 - self.ema_decay) * self.current_x_mask
        self.ema_y_mask = self.ema_decay * self.ema_y_mask + (1 - self.ema_decay) * self.current_y_mask

        # Store prediction history for ensemble
        self.prediction_history.append({
            'logits': self.current_logits.clone(),
            'x_mask': self.current_x_mask.clone(),
            'y_mask': self.current_y_mask.clone()
        })
        
        # Compute uncertainty
        uncertainty = UncertaintyQuantification.entropy_uncertainty(self.current_logits)
        self.uncertainty_history.append(uncertainty.mean().item())
        
        # Trim history to max length
        if len(self.prediction_history) > self.max_history_length:
            self.prediction_history.pop(0)
            self.uncertainty_history.pop(0)

        solution_contributions = []
        
        # Candidate solutions with different methods
        candidates = [
            ('current', self.current_logits, self.current_x_mask, self.current_y_mask),
            ('ema', self.ema_logits, self.ema_x_mask, self.ema_y_mask)
        ]
        
        # Add ensemble predictions if we have enough history
        if len(self.prediction_history) >= 3:
            # Uncertainty-weighted ensemble
            recent_logits = [p['logits'] for p in self.prediction_history[-5:]]
            recent_uncertainties = torch.tensor(self.uncertainty_history[-5:])
            
            if len(recent_logits) > 1:
                ensemble_logits = EnsembleMethod.uncertainty_weighted(
                    recent_logits, recent_uncertainties
                )
                ensemble_x_mask = EnsembleMethod.weighted_average([p['x_mask'] for p in self.prediction_history[-5:]])
                ensemble_y_mask = EnsembleMethod.weighted_average([p['y_mask'] for p in self.prediction_history[-5:]])
                
                candidates.append(('ensemble', ensemble_logits, ensemble_x_mask, ensemble_y_mask))

        for method_name, logits_set, x_mask_set, y_mask_set in candidates:
            # Get the solution and the score.
            solution, uncertainty = self._postprocess_solution(logits_set, x_mask_set, y_mask_set)
            hashed_solution = hash(solution)
            
            # Enhanced scoring with multiple factors
            confidence_score = -10 * uncertainty
            recency_bonus = 2 if method_name == 'current' else 0
            ensemble_bonus = 3 if method_name == 'ensemble' else 0
            ema_penalty = -4 if method_name == 'ema' else 0
            warmup_penalty = -10 if train_step < 150 else 0
            
            score = confidence_score + recency_bonus + ensemble_bonus + ema_penalty + warmup_penalty

            # Accumulate scores for solutions.
            solution_contributions.append((hashed_solution, score))
            self.solution_hashes_count[hashed_solution] = float(np.logaddexp(
                self.solution_hashes_count.get(hashed_solution, -np.inf), score))

            self._update_top_solutions(hashed_solution, solution)

        self.solution_contributions_log.append(solution_contributions)
        self.solution_picks_history.append([hash(sol) for sol in [
            self.solution_most_frequent, self.solution_second_most_frequent, self.solution_third_most_frequent]])

    def _update_top_solutions(self, hashed, solution):
        """Keeps track of the top three solutions with highest scores."""
        # Initialize solutions if needed
        if self.solution_most_frequent is None:
            self.solution_most_frequent = solution
        if self.solution_second_most_frequent is None:
            self.solution_second_most_frequent = solution
        if self.solution_third_most_frequent is None:
            self.solution_third_most_frequent = solution

        current_score = self.solution_hashes_count[hashed]
        most_score = self.solution_hashes_count.get(hash(self.solution_most_frequent), -np.inf)
        second_score = self.solution_hashes_count.get(hash(self.solution_second_most_frequent), -np.inf)
        third_score = self.solution_hashes_count.get(hash(self.solution_third_most_frequent), -np.inf)

        # Update rankings
        if current_score > most_score and hashed != hash(self.solution_most_frequent):
            self.solution_third_most_frequent = self.solution_second_most_frequent
            self.solution_second_most_frequent = self.solution_most_frequent
            self.solution_most_frequent = solution
        elif current_score > second_score and hashed != hash(self.solution_second_most_frequent):
            self.solution_third_most_frequent = self.solution_second_most_frequent
            self.solution_second_most_frequent = solution
        elif current_score > third_score and hashed != hash(self.solution_third_most_frequent):
            self.solution_third_most_frequent = solution

    def best_crop(self, prediction, x_mask, x_length, y_mask, y_length):
        x_start, x_end = self._best_slice_point(x_mask, x_length)
        y_start, y_end = self._best_slice_point(y_mask, y_length)
        return prediction[..., x_start:x_end, y_start:y_end]

    def _best_slice_point(self, mask, length):
        if self.task.in_out_same_size or self.task.all_out_same_size:
            search_lengths = [length]
        else:
            search_lengths = list(range(1, mask.shape[0]+1))
        max_logprob, best_slice_start, best_slice_end = None, None, None

        for length in search_lengths:
            logprobs = torch.stack([
                -torch.sum(mask[:offset]) + torch.sum(mask[offset:offset + length]) - torch.sum(mask[offset + length:])
                for offset in range(mask.shape[0] - length + 1)
            ])
            if max_logprob is None or torch.max(logprobs) > max_logprob:
                max_logprob = torch.max(logprobs)
                best_slice_start = torch.argmax(logprobs).item()
                best_slice_end = best_slice_start + length

        return best_slice_start, best_slice_end

    def _postprocess_solution(self, prediction, x_mask, y_mask):  # prediction must be example, color, x, y
        """Postprocess a solution and compute some variables that are used to calculate the score."""
        colors = torch.argmax(prediction, dim=1)  # example, x, y
        uncertainties = torch.logsumexp(prediction, dim=1) - torch.amax(prediction, dim=1)  # example, x, y
        solution_slices, uncertainty_values = [], []  # example, x, y; example

        for example_num in range(self.task.n_test):
            x_length = None
            y_length = None
            if self.task.in_out_same_size or self.task.all_out_same_size:
                x_length = self.task.shapes[self.task.n_train+example_num][1][0]
                y_length = self.task.shapes[self.task.n_train+example_num][1][1]
            solution_slice = self.best_crop(colors[example_num],
                                            x_mask[example_num],
                                            x_length,
                                            y_mask[example_num],
                                            y_length)  # x, y
            uncertainty_slice = self.best_crop(uncertainties[example_num],
                                               x_mask[example_num],
                                               x_length,
                                               y_mask[example_num],
                                               y_length)  # x, y

            solution_slices.append(solution_slice.cpu().numpy().tolist())
            uncertainty_values.append(float(np.mean(uncertainty_slice.cpu().numpy())))

        for example in solution_slices:
            for row in example:
                for i, val in enumerate(row):
                    row[i] = self.task.colors[val]

        solution_slices = tuple(tuple(tuple(row) for row in example) for example in solution_slices)
        return solution_slices, np.mean(uncertainty_values)


def save_predictions(loggers, fname='predictions.npz'):
    """Saves solution score contributions and history of chosen solutions."""
    np.savez(fname,
             solution_contribution_logs=[logger.solution_contributions_log for logger in loggers],
             solution_picks_histories=[logger.solution_picks_history for logger in loggers])


def plot_accuracy(true_solution_hashes, fname='predictions.npz'):
    """Plots accuracy curve over training iterations."""
    stored_data = np.load(fname, allow_pickle=True)
    solution_picks_histories = stored_data['solution_picks_histories']

    n_tasks = len(solution_picks_histories)
    n_iterations = len(solution_picks_histories[0])

    correct = np.array([[
        int(any(hash_ == true_solution_hashes[task_num] for hash_ in solution_pair))
        for solution_pair in task_history
    ] for task_num, task_history in enumerate(solution_picks_histories)])

    accuracy_curve = correct.mean(axis=0)

    plt.figure()
    plt.plot(np.arange(n_iterations), accuracy_curve, 'k-')
    plt.savefig('accuracy_curve.pdf', bbox_inches='tight')
    plt.close()