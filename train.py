import time
import math

import numpy as np
import torch
import torch.nn.functional as F

import preprocessing
import arc_compressor
import multitensor_systems
import layers
import solution_selection
import visualization


"""
This file trains a model for every ARC-AGI task in a split.
Enhanced with curriculum learning and improved optimization.
"""

np.random.seed(0)
torch.manual_seed(0)

class CurriculumScheduler:
    """Curriculum learning scheduler for progressive difficulty"""
    
    def __init__(self, total_steps=2000):
        self.total_steps = total_steps
        self.difficulty_phases = [
            (0.3, 0.3),    # Easy phase: 30% steps, max 30% difficulty
            (0.6, 0.6),    # Medium phase: next 30% steps, max 60% difficulty  
            (1.0, 1.0)     # Hard phase: remaining steps, full difficulty
        ]
    
    def get_difficulty_factor(self, step):
        """Get current difficulty factor based on training step"""
        progress = step / self.total_steps
        
        for phase_progress, max_difficulty in self.difficulty_phases:
            if progress <= phase_progress:
                phase_start = 0
                for i, (prev_progress, _) in enumerate(self.difficulty_phases):
                    if prev_progress < phase_progress:
                        phase_start = prev_progress
                
                phase_local_progress = (progress - phase_start) / (phase_progress - phase_start)
                return min(max_difficulty, phase_local_progress * max_difficulty)
        
        return 1.0  # Full difficulty

class LossManager:
    """Enhanced loss computation with multiple components"""
    
    @staticmethod
    def compute_confidence_loss(predictions, confidence_threshold=0.8):
        """Encourage high confidence predictions"""
        probs = F.softmax(predictions, dim=-1)
        max_probs = torch.max(probs, dim=-1)[0]
        confidence_loss = F.relu(confidence_threshold - max_probs).mean()
        return confidence_loss
    
    @staticmethod
    def compute_consistency_loss(current_pred, previous_pred, weight=0.1):
        """Encourage consistency between consecutive predictions"""
        if previous_pred is None:
            return torch.tensor(0.0)
        
        consistency_loss = F.mse_loss(current_pred, previous_pred)
        return weight * consistency_loss
    
    @staticmethod
    def compute_pattern_loss(predictions, targets, pattern_weight=0.05):
        """Additional loss for pattern-specific objectives"""
        # Simple pattern regularization - encourage local smoothness
        if len(predictions.shape) >= 4:  # Has spatial dimensions
            # Spatial smoothness
            dx = predictions[..., 1:, :] - predictions[..., :-1, :]
            dy = predictions[..., :, 1:] - predictions[..., :, :-1]
            smoothness_loss = torch.mean(dx**2) + torch.mean(dy**2)
            return pattern_weight * smoothness_loss
        
        return torch.tensor(0.0)

class OptimizerManager:
    """Enhanced optimizer with scheduling and adaptive learning rates"""
    
    @staticmethod
    def create_optimizer(model_weights, base_lr=0.01):
        """Create optimizer with adaptive parameters"""
        return torch.optim.AdamW(model_weights, lr=base_lr, betas=(0.9, 0.999), weight_decay=1e-4)
    
    @staticmethod
    def get_learning_rate(optimizer, step, total_steps, warmup_steps=100):
        """Compute learning rate with warmup and cosine decay"""
        if step < warmup_steps:
            # Linear warmup
            lr_scale = step / warmup_steps
        else:
            # Cosine decay
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))
        
        base_lr = optimizer.param_groups[0]['lr']
        new_lr = base_lr * lr_scale
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
        
        return new_lr


def mask_select_logprobs(mask, length):
    """
    Figure out the unnormalized log probability of taking each slice given the output mask.
    """
    logprobs = []
    for offset in range(mask.shape[0]-length+1):
        logprob = -torch.sum(mask[:offset])
        logprob = logprob + torch.sum(mask[offset:offset+length])
        logprob = logprob - torch.sum(mask[offset+length:])
        logprobs.append(logprob)
    logprobs = torch.stack(logprobs, dim=0)
    log_partition = torch.logsumexp(logprobs, dim=0)
    return log_partition, logprobs

def take_step(task, model, optimizer, train_step, train_history_logger, total_steps=2000):
    """
    Enhanced training step with curriculum learning and improved loss function.
    Args:
        task (Task): The ARC-AGI task containing the problem.
        model (ArcCompressor): The VAE decoder model to run the forward pass with.
        optimizer (torch.optim.Optimizer): The optimizer used to take the step on the model weights.
        train_step (int): The training iteration number.
        train_history_logger (Logger): A logger object used for logging the forward pass outputs
                of the model, as well as accuracy and other things.
        total_steps (int): Total number of training steps for curriculum scheduling.
    """
    # Initialize managers
    curriculum = CurriculumScheduler(total_steps)
    loss_manager = LossManager()
    
    # Update learning rate
    OptimizerManager.get_learning_rate(optimizer, train_step, total_steps)
    
    # Get curriculum difficulty
    difficulty_factor = curriculum.get_difficulty_factor(train_step)

    optimizer.zero_grad()
    logits, x_mask, y_mask, KL_amounts, KL_names, = model.forward()
    logits = torch.cat([torch.zeros_like(logits[:,:1,:,:]), logits], dim=1)  # add black color to logits

    # Compute the total KL loss with curriculum weighting
    total_KL = 0
    for KL_amount in KL_amounts:
        total_KL = total_KL + torch.sum(KL_amount)
    
    # Apply curriculum weighting to KL loss
    total_KL = difficulty_factor * total_KL

    # Compute the reconstruction error
    reconstruction_error = 0
    for example_num in range(task.n_examples):  # sum over examples
        for in_out_mode in range(2):  # sum over in/out grid per example
            if example_num >= task.n_train and in_out_mode == 1:
                continue

            # Determine whether the grid size is already known.
            # If not, there is an extra term in the reconstruction error, corresponding to
            # the probability of reconstructing the correct grid size.
            grid_size_uncertain = not (task.in_out_same_size or task.all_out_same_size and in_out_mode==1 or task.all_in_same_size and in_out_mode==0)
            if grid_size_uncertain:
                coefficient = 0.01**max(0, 1-train_step/100)
            else:
                coefficient = 1
            logits_slice = logits[example_num,:,:,:,in_out_mode]  # color, x, y
            problem_slice = task.problem[example_num,:,:,in_out_mode]  # x, y
            output_shape = task.shapes[example_num][in_out_mode]
            x_log_partition, x_logprobs = mask_select_logprobs(coefficient*x_mask[example_num,:,in_out_mode], output_shape[0])
            y_log_partition, y_logprobs = mask_select_logprobs(coefficient*y_mask[example_num,:,in_out_mode], output_shape[1])
            # Account for probability of getting right grid size, if grid size is not known
            if grid_size_uncertain:
                x_log_partitions = []
                y_log_partitions = []
                for length in range(1, x_mask.shape[1]+1):
                    x_log_partitions.append(mask_select_logprobs(coefficient*x_mask[example_num,:,in_out_mode], length)[0])
                for length in range(1, y_mask.shape[1]+1):
                    y_log_partitions.append(mask_select_logprobs(coefficient*y_mask[example_num,:,in_out_mode], length)[0])
                x_log_partition = torch.logsumexp(torch.stack(x_log_partitions, dim=0), dim=0)
                y_log_partition = torch.logsumexp(torch.stack(y_log_partitions, dim=0), dim=0)

            # Given that we have the correct grid size, get the reconstruction error of getting the colors right
            logprobs = [[] for x_offset in range(x_logprobs.shape[0])]  # x, y
            for x_offset in range(x_logprobs.shape[0]):
                for y_offset in range(y_logprobs.shape[0]):
                    logprob = x_logprobs[x_offset] - x_log_partition + y_logprobs[y_offset] - y_log_partition  # given the correct grid size,
                    logits_crop = logits_slice[:,x_offset:x_offset+output_shape[0],y_offset:y_offset+output_shape[1]]  # c, x, y
                    target_crop = problem_slice[:output_shape[0],:output_shape[1]]  # x, y
                    logprob = logprob - torch.nn.functional.cross_entropy(logits_crop[None,...], target_crop[None,...], reduction='sum')  # calculate the error for the colors.
                    logprobs[x_offset].append(logprob)
            logprobs = torch.stack([torch.stack(logprobs_, dim=0) for logprobs_ in logprobs], dim=0)  # x, y
            if grid_size_uncertain:
                coefficient = 0.1**max(0, 1-train_step/100)
            else:
                coefficient = 1
            logprob = torch.logsumexp(coefficient*logprobs, dim=(0,1))/coefficient  # Aggregate for all possible grid sizes
            reconstruction_error = reconstruction_error - logprob

    # Enhanced loss computation with additional components
    base_loss = total_KL + 10 * reconstruction_error
    
    # Add confidence loss to encourage confident predictions
    confidence_loss = loss_manager.compute_confidence_loss(logits)
    
    # Add pattern regularization
    pattern_loss = loss_manager.compute_pattern_loss(logits, task.problem)
    
    # Get previous prediction for consistency if available
    previous_pred = getattr(train_history_logger, 'previous_logits', None)
    consistency_loss = loss_manager.compute_consistency_loss(logits, previous_pred)
    
    # Store current prediction for next step
    train_history_logger.previous_logits = logits.detach().clone()
    
    # Combine all loss components with curriculum weighting
    total_loss = (base_loss + 
                  0.1 * confidence_loss + 
                  0.05 * pattern_loss + 
                  0.1 * consistency_loss)
    
    # Apply gradient clipping for stability
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.weights_list, max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()

    # Performance recording
    train_history_logger.log(train_step,
                             logits,
                             x_mask,
                             y_mask,
                             KL_amounts,
                             KL_names,
                             total_KL,
                             reconstruction_error,
                             total_loss)


if __name__ == "__main__":
    start_time = time.time()

    task_nums = list(range(400))
    split = "training"  # "training", "evaluation, or "test"

    # Preprocess all tasks, make models, optimizers, and loggers. Make plots.
    tasks = preprocessing.preprocess_tasks(split, task_nums)
    models = []
    optimizers = []
    train_history_loggers = []
    for task in tasks:
        model = arc_compressor.ARCCompressor(task)
        models.append(model)
        optimizer = torch.optim.Adam(model.weights_list, lr=0.01, betas=(0.5, 0.9))
        optimizers.append(optimizer)
        train_history_logger = solution_selection.Logger(task)
        visualization.plot_problem(train_history_logger)
        train_history_loggers.append(train_history_logger)

    # Get the solution hashes so that we can check for correctness
    true_solution_hashes = [task.solution_hash for task in tasks]

    # Train the models one by one
    for i, (task, model, optimizer, train_history_logger) in enumerate(zip(tasks, models, optimizers, train_history_loggers)):
        n_iterations = 2000
        for train_step in range(n_iterations):
            take_step(task, model, optimizer, train_step, train_history_logger)
        visualization.plot_solution(train_history_logger)
        solution_selection.save_predictions(train_history_loggers[:i+1])
        solution_selection.plot_accuracy(true_solution_hashes)

    # Write down how long it all took
    with open('timing_result.txt', 'w') as f:
        f.write("Time elapsed in seconds: " + str(time.time() - start_time))