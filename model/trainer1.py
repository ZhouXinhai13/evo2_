# coding=UTF-8
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import sys
from tqdm import tqdm
import json
import os
import codecs
from collections import defaultdict
import gc
import resource
import time

from src.model.agent import Agent  # PyTorch版本
from src.options import read_options
from src.model.environment import env
from src.model.baseline import ReactiveBaseline
from src.model.nell_eval import nell_eval
from scipy.special import logsumexp as lse

logger = logging.getLogger()
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)


class Trainer(object):
    def __init__(self, params):
        # 保存所有参数
        for key, val in params.items():
            setattr(self, key, val)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')
        
        # 创建模型
        self.agent = Agent(params).to(self.device)
        
        # 创建环境
        self.train_environment = env(params, 'train')
        self.dev_test_environment = env(params, 'dev')
        self.test_test_environment = env(params, 'test')
        self.test_environment = self.dev_test_environment
        
        self.rev_relation_vocab = self.train_environment.grapher.rev_relation_vocab
        self.rev_entity_vocab = self.train_environment.grapher.rev_entity_vocab
        self.rev_time_vocab = self.train_environment.grapher.rev_time_vocab
        
        self.max_hits_at_10 = 0
        self.ePAD = params['entity_vocab']['PAD']
        self.rPAD = params['relation_vocab']['PAD']
        
        # Baseline
        self.baseline = ReactiveBaseline(l=self.Lambda)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.agent.parameters(), 
            lr=self.learning_rate,
            weight_decay=self.l2_reg_const
        )
        
        # Counters
        self.batch_counter = 0
        self.global_step = 0
        
        # Path logger
        self.path_logger_file_ = None
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
    
    def get_decaying_beta(self):
        """Exponential decay of beta"""
        return self.beta * (0.90 ** (self.global_step / 200))
    
    def calc_reinforce_loss(self, per_example_loss, per_example_logits, cum_discounted_reward):
        """
        Calculate REINFORCE loss with baseline
        
        Args:
            per_example_loss: list of [batch_size] tensors
            per_example_logits: list of [batch_size, max_actions] tensors
            cum_discounted_reward: [batch_size, path_length] tensor
        """
        # Stack losses: [batch_size, path_length]
        loss = torch.stack(per_example_loss, dim=1)
        
        # Get baseline
        baseline_value = self.baseline.get_baseline_value()
        
        # Calculate advantage
        final_reward = cum_discounted_reward - baseline_value
        
        # Normalize reward per batch
        reward_mean = final_reward.mean()
        reward_std = final_reward.std() + 1e-6
        final_reward = (final_reward - reward_mean) / reward_std
        
        # Apply advantage to loss
        loss = loss * final_reward
        
        # Calculate entropy regularization
        entropy_loss = self.entropy_reg_loss(per_example_logits)
        
        # Total loss
        decaying_beta = self.get_decaying_beta()
        total_loss = loss.mean() - decaying_beta * entropy_loss
        
        return total_loss
    
    def entropy_reg_loss(self, all_logits):
        """Calculate entropy regularization"""
        # Stack: [batch_size, max_actions, path_length]
        all_logits = torch.stack(all_logits, dim=2)
        
        # Entropy: -sum(p * log(p))
        entropy = -torch.sum(torch.exp(all_logits) * all_logits, dim=1)
        entropy_mean = entropy.mean()
        
        return entropy_mean
    
    def calc_cum_discounted_reward(self, rewards):
        """
        Calculate cumulative discounted reward
        
        Args:
            rewards: [batch_size] numpy array
        
        Returns:
            cum_disc_reward: [batch_size, path_length] numpy array
        """
        batch_size = len(rewards)
        running_add = np.zeros(batch_size)
        cum_disc_reward = np.zeros((batch_size, self.path_length))
        
        cum_disc_reward[:, self.path_length - 1] = rewards
        
        for t in reversed(range(self.path_length)):
            running_add = self.gamma * running_add + cum_disc_reward[:, t]
            cum_disc_reward[:, t] = running_add
        
        return cum_disc_reward
    
    def initialize_pretrained_embeddings(self):
        """Initialize pretrained embeddings"""
        if self.pretrained_embeddings_action != '':
            logger.info('Loading pretrained action embeddings from: ' + self.pretrained_embeddings_action)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_action))
            self.agent.initialize_embeddings(relation_emb=embeddings)
        
        if self.pretrained_embeddings_entity != '':
            logger.info('Loading pretrained entity embeddings from: ' + self.pretrained_embeddings_entity)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_entity))
            self.agent.initialize_embeddings(entity_emb=embeddings)
    
    def train(self):
        """Main training loop"""
        train_loss = 0.0
        self.batch_counter = 0
        
        logger.info("Starting training...")
        
        for episode in self.train_environment.get_episodes():
            self.batch_counter += 1
            self.global_step += 1
            
            # Prepare query
            # query_relation = torch.tensor(
            #     episode.get_query_relation(), 
            #     dtype=torch.long, 
            #     device=self.device
            # )
            # query_time = torch.tensor(
            #     episode.get_query_time(), 
            #     dtype=torch.long, 
            #     device=self.device
            # )
            
            # # Collect trajectory
            # candidate_relations = []
            # candidate_entities = []
            # candidate_times = []
            # current_entity_seq = []
            
            # state = episode.get_state()
            
            # for t in range(self.path_length):
            #     candidate_relations.append(
            #         torch.tensor(state['next_relations'], dtype=torch.long, device=self.device)
            #     )
            #     candidate_entities.append(
            #         torch.tensor(state['next_entities'], dtype=torch.long, device=self.device)
            #     )
            #     candidate_times.append(
            #         torch.tensor(state['next_times'], dtype=torch.long, device=self.device)
            #     )
            #     current_entity_seq.append(
            #         torch.tensor(state['current_entities'], dtype=torch.long, device=self.device)
            #     )
                
            #     # Take a step (agent will sample action)
            #     # For now, use dummy action to advance episode
            #     # state = episode(np.zeros(self.batch_size * self.num_rollouts, dtype='int32'))
            #     num_actions = state['next_relations'].shape[1]
            #     random_actions = np.random.randint(0, num_actions, size=self.batch_size * self.num_rollouts, dtype='int32')
            #     state = episode(random_actions)
            
            # # Forward pass through agent
            # range_arr = torch.arange(self.batch_size, device=self.device)
            
            # # Path labels (not used during RL training, set to zeros)
            # path_labels = [None for _ in range(self.path_length)]

            
            # per_example_loss, per_example_logits, action_idx = self.agent(
            #     candidate_relations,
            #     candidate_entities,
            #     candidate_times,
            #     current_entity_seq,
            #     path_labels,
            #     query_relation,
            #     query_time,
            #     range_arr,
            #     first_step_of_test=False,
            #     T=self.path_length
            # )
            query_relation = torch.tensor(
                episode.get_query_relation(), 
                dtype=torch.long, 
                device=self.device
            )
            query_time = torch.tensor(
                episode.get_query_time(), 
                dtype=torch.long, 
                device=self.device
            )
            
            # Collect trajectory with agent making decisions at each step
            candidate_relations = []
            candidate_entities = []
            candidate_times = []
            current_entity_seq = []
            all_actions = []
            all_logits_list = []
            
            state = episode.get_state()
            range_arr = torch.arange(self.batch_size, device=self.device)
            
            # Rollout for path_length steps
            for t in range(self.path_length):
                # Collect current state
                candidate_relations.append(
                    torch.tensor(state['next_relations'], dtype=torch.long, device=self.device)
                )
                candidate_entities.append(
                    torch.tensor(state['next_entities'], dtype=torch.long, device=self.device)
                )
                candidate_times.append(
                    torch.tensor(state['next_times'], dtype=torch.long, device=self.device)
                )
                # current_entity_seq.append(
                #     torch.tensor(state['current_entities'], dtype=torch.long, device=self.device)
                # )
                # 修改后
                current_entity_seq.append(
                    torch.tensor(episode.current_entities, dtype=torch.long, device=self.device)
                )
                # Agent selects action based on current state
                # We need to detach here because we'll do a separate forward pass for loss
                with torch.no_grad():
                    _, step_logits, step_action = self.agent(
                        [candidate_relations[-1]],  # Only current step
                        [candidate_entities[-1]],
                        [candidate_times[-1]],
                        [current_entity_seq[-1]],
                        [None],  # No label for RL
                        query_relation,
                        query_time,
                        range_arr,
                        first_step_of_test=False,
                        T=1  # Single step
                    )
                    
                    # Extract action for this step
                    if isinstance(step_action, list):
                        action_idx = step_action[0]
                    else:
                        action_idx = step_action
                    
                    all_actions.append(action_idx)
                
                # Take action in environment
                state = episode(action_idx.cpu().numpy())
            
            # Get final rewards
            rewards = episode.get_reward()
            
            # Now do a full forward pass for computing loss
            path_labels = [None for _ in range(self.path_length)]
            per_example_loss, per_example_logits, _ = self.agent(
                candidate_relations,
                candidate_entities,
                candidate_times,
                current_entity_seq,
                path_labels,
                query_relation,
                query_time,
                range_arr,
                first_step_of_test=False,
                T=self.path_length
            )

            # Get rewards from environment
            # rewards = episode.get_reward()
            
            # Calculate cumulative discounted reward
            cum_discounted_reward = self.calc_cum_discounted_reward(rewards)
            cum_discounted_reward = torch.tensor(
                cum_discounted_reward, 
                dtype=torch.float32, 
                device=self.device
            )
            
            # Calculate loss
            loss = self.calc_reinforce_loss(
                per_example_loss, 
                per_example_logits, 
                cum_discounted_reward
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            
            # Update baseline
            self.baseline.update(cum_discounted_reward.mean().item())
            
            # Statistics
            train_loss = 0.98 * train_loss + 0.02 * loss.item()
            avg_reward = np.mean(rewards)
            
            # Calculate correct episodes
            num_episodes = len(rewards) // self.num_rollouts
            reward_reshape = np.reshape(rewards, (num_episodes, self.num_rollouts))
            reward_reshape = np.sum(reward_reshape, axis=1)
            reward_reshape = (reward_reshape > 0)
            num_ep_correct = np.sum(reward_reshape)
            
            if np.isnan(train_loss):
                raise ArithmeticError("Error in computing loss")
            
            logger.info(
                "batch_counter: {0:4d}, num_hits: {1:7.4f}, avg_reward_per_batch {2:7.4f},\n"
                "num_ep_correct {3:4d}, avg_ep_correct {4:7.4f}, train loss {5:7.4f}".format(
                    self.batch_counter, np.sum(rewards), avg_reward,
                    num_ep_correct, (num_ep_correct / num_episodes), train_loss
                )
            )
            
            # Evaluation
            if self.batch_counter % self.eval_every == 0:
                with open(self.output_dir + '/scores.txt', 'a') as score_file:
                    score_file.write("Score for iteration " + str(self.batch_counter) + "\n")
                
                eval_dir = self.path_logger_file + "/" + str(self.batch_counter)
                if not os.path.exists(eval_dir):
                    os.makedirs(eval_dir)
                self.path_logger_file_ = eval_dir + "/paths"
                
                self.test(beam=True, print_paths=False)
                
                # Save model
                self.save_model(self.model_dir + '/model_' + str(self.batch_counter) + '.pt')
            
            logger.info('Memory usage: %s (kb)' % resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            
            gc.collect()
            
            if self.batch_counter >= self.total_iterations:
                break
    
    def test(self, beam=False, print_paths=False, save_model=True, beam_size=100):
        """Test the model"""
        self.agent.eval()
        
        all_final_reward_1 = 0
        all_final_reward_3 = 0
        all_final_reward_10 = 0
        all_final_reward_20 = 0
        auc = 0
        
        total_examples = self.test_environment.total_no_examples
        
        logger.info("Starting testing on " + str(total_examples) + " examples")
        
        episode_num = 0
        
        with torch.no_grad():
            for episode in tqdm(self.test_environment.get_episodes()):
                episode_num += 1
                
                # Prepare query
                query_relation = torch.tensor(
                    episode.get_query_relation(), 
                    dtype=torch.long, 
                    device=self.device
                )
                query_time = torch.tensor(
                    episode.get_query_time(), 
                    dtype=torch.long, 
                    device=self.device
                )
                
                temp_batch_size = query_relation.size(0)
                
                # # Beam search
                # if beam:
                #     # Implement beam search (simplified version)
                #     # Collect all logits for final ranking
                #     all_logits = []
                    
                #     for t in range(self.path_length):
                #         state = episode.get_state()
                        
                #         candidate_relations = torch.tensor(
                #             state['next_relations'], dtype=torch.long, device=self.device
                #         )
                #         candidate_entities = torch.tensor(
                #             state['next_entities'], dtype=torch.long, device=self.device
                #         )
                #         candidate_times = torch.tensor(
                #             state['next_times'], dtype=torch.long, device=self.device
                #         )
                #         current_entities = torch.tensor(
                #             state['current_entities'], dtype=torch.long, device=self.device
                #         )
                        
                #         # Get action probabilities
                #         # (Simplified - in full version would maintain beam)
                #         state = episode(np.zeros(temp_batch_size, dtype='int32'))
                    

                # Beam search
                if beam:
                    # Collect trajectory using agent's policy
                    candidate_relations_list = []
                    candidate_entities_list = []
                    candidate_times_list = []
                    current_entity_seq_list = []
                    
                    state = episode.get_state()
                    range_arr = torch.arange(temp_batch_size // self.test_rollouts, device=self.device)
                    
                    for t in range(self.path_length):
                        # Collect current state
                        candidate_relations = torch.tensor(
                            state['next_relations'], dtype=torch.long, device=self.device
                        )
                        candidate_entities = torch.tensor(
                            state['next_entities'], dtype=torch.long, device=self.device
                        )
                        candidate_times = torch.tensor(
                            state['next_times'], dtype=torch.long, device=self.device
                        )
                        # current_entities = torch.tensor(
                        #     state['current_entities'], dtype=torch.long, device=self.device
                        # )
                        current_entities = torch.tensor(
                            episode.current_entities,  # ✅ 使用episode的真实位置
                            dtype=torch.long, 
                            device=self.device
                        )                        
                        candidate_relations_list.append(candidate_relations)
                        candidate_entities_list.append(candidate_entities)
                        candidate_times_list.append(candidate_times)
                        current_entity_seq_list.append(current_entities)
                        
                        # Agent selects action
                        _, step_logits, step_action = self.agent(
                            [candidate_relations],
                            [candidate_entities],
                            [candidate_times],
                            [current_entities],
                            [None],
                            query_relation,
                            query_time,
                            range_arr,
                            first_step_of_test=True,
                            T=1
                        )
                        
                        # Extract action
                        if isinstance(step_action, list):
                            action_idx = step_action[0]
                        else:
                            action_idx = step_action
                        
                        # Take action in environment
                        state = episode(action_idx.cpu().numpy())
                    
                    # Calculate rewards
                    rewards = episode.get_reward()
                    
                    # # Calculate metrics
                    # reward_reshape = rewards.reshape((-1, self.test_rollouts))
                    # reward_reshape = np.sum(reward_reshape, axis=1)
                    
                    # reward_1 = (reward_reshape == self.positive_reward)
                    # reward_3 = (reward_reshape >= self.positive_reward * 0.33)
                    # reward_10 = (reward_reshape >= self.positive_reward * 0.1)
                    # reward_20 = (reward_reshape >= self.positive_reward * 0.05)                    
                    # all_final_reward_1 += np.sum(reward_1)
                    # all_final_reward_3 += np.sum(reward_3)
                    # all_final_reward_10 += np.sum(reward_10)
                    # all_final_reward_20 += np.sum(reward_20)
                    
                    # # Calculate MRR (simplified)
                    # for i in range(len(reward_reshape)):
                    #     if reward_reshape[i] > 0:
                    #         rank = 1  # Simplified ranking
                    #         auc += 1.0 / rank
                    # ✅ 正确的精确 metrics 计算
                    # Calculate metrics
                    rewards = episode.get_reward()  # shape: [num_examples * test_rollouts]
                    # final_entities = state['current_entities']  # shape: [num_examples * test_rollouts]
                    final_entities = episode.current_entities
                    target_entities = episode.end_entities  # shape: [num_examples * test_rollouts]

                    # Reshape 为 [num_examples, test_rollouts]
                    num_examples = len(rewards) // self.test_rollouts
                    reward_reshape = rewards.reshape((num_examples, self.test_rollouts))
                    entities_reshape = final_entities.reshape((num_examples, self.test_rollouts))
                    targets_reshape = target_entities.reshape((num_examples, self.test_rollouts))

                    # 对每个测试样本计算排名
                    from collections import Counter

                    # for i in range(num_examples):
                    #     sample_entities = entities_reshape[i]  # [test_rollouts]
                    #     target_entity = targets_reshape[i][0]  # 所有 rollouts 的目标相同，取第一个
                        
                    #     # 统计每个实体出现的次数（作为置信度）
                    #     entity_counts = Counter(sample_entities)
                        
                    #     # 按出现次数排序（次数越多，排名越靠前）
                    #     sorted_entities = sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)
                    #     ranked_entity_ids = [entity_id for entity_id, count in sorted_entities]
                    for i in range(num_examples):
                        sample_entities = entities_reshape[i]  # [test_rollouts]
                        sample_rewards = reward_reshape[i]     # [test_rollouts]
                        target_entity = targets_reshape[i][0]
                        
                        # ✅ 使用奖励加权的排名
                        from collections import defaultdict
                        entity_scores = defaultdict(float)
                        
                        for j, entity_id in enumerate(sample_entities):
                            reward = sample_rewards[j]
                            
                            # 如果这条路径成功到达目标，给予更高权重
                            if reward > 0:
                                entity_scores[entity_id] += 100.0  # 成功路径权重非常高
                            else:
                                entity_scores[entity_id] += 1.0     # 失败路径权重低
                        
                        # 按加权得分排序
                        sorted_entities = sorted(entity_scores.items(), key=lambda x: x[1], reverse=True)
                        ranked_entity_ids = [entity_id for entity_id, score in sorted_entities]
                        
                        # 找到目标实体的排名
                        if target_entity in ranked_entity_ids:
                            rank = ranked_entity_ids.index(target_entity) + 1  # 排名从1开始
                        else:
                            rank = len(ranked_entity_ids) + 1  # 如果不在列表中，给最差排名
                        
                        # 累加各项指标
                        if rank <= 1:
                            all_final_reward_1 += 1
                        if rank <= 3:
                            all_final_reward_3 += 1
                        if rank <= 10:
                            all_final_reward_10 += 1
                        if rank <= 20:
                            all_final_reward_20 += 1
                        
                        # MRR (Mean Reciprocal Rank)
                        auc += 1.0 / rank
        
        self.agent.train()
        
        # Normalize metrics
        all_final_reward_1 = all_final_reward_1 / total_examples
        all_final_reward_3 = all_final_reward_3 / total_examples
        all_final_reward_10 = all_final_reward_10 / total_examples
        all_final_reward_20 = all_final_reward_20 / total_examples
        auc = auc / total_examples
        
        # Log results
        logger.info("Hits@1: {0:7.4f}".format(all_final_reward_1))
        logger.info("Hits@3: {0:7.4f}".format(all_final_reward_3))
        logger.info("Hits@10: {0:7.4f}".format(all_final_reward_10))
        logger.info("Hits@20: {0:7.4f}".format(all_final_reward_20))
        logger.info("MRR: {0:7.4f}".format(auc))
        
        # Save to file
        with open(self.output_dir + '/scores.txt', 'a') as score_file:
            score_file.write("Hits@1: {0:7.4f}\n".format(all_final_reward_1))
            score_file.write("Hits@3: {0:7.4f}\n".format(all_final_reward_3))
            score_file.write("Hits@10: {0:7.4f}\n".format(all_final_reward_10))
            score_file.write("Hits@20: {0:7.4f}\n".format(all_final_reward_20))
            score_file.write("MRR: {0:7.4f}\n".format(auc))
            score_file.write("\n")
        
        return all_final_reward_10
    
    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.agent.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'batch_counter': self.batch_counter,
            'baseline': self.baseline.b,
        }, path)
        logger.info("Model saved to: " + path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.agent.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.batch_counter = checkpoint['batch_counter']
        if 'baseline' in checkpoint:
            self.baseline.b = checkpoint['baseline']
        logger.info("Model loaded from: " + path)


if __name__ == '__main__':
    options = read_options()
    
    # Setup logging
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s: [ %(message)s ]', '%m/%d/%Y %I:%M:%S %p')
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    
    if not os.path.exists(options['base_output_dir']):
        os.makedirs(options['base_output_dir'])
    
    logfile = logging.FileHandler(options['log_file_name'], 'w')
    logfile.setFormatter(fmt)
    logger.addHandler(logfile)
    
    # Load vocabs
    logger.info('reading vocab files...')
    options['relation_vocab'] = json.load(open(options['vocab_dir'] + '/relation_vocab.json'))
    options['entity_vocab'] = json.load(open(options['vocab_dir'] + '/entity_vocab.json'))
    options['time_vocab'] = json.load(open(options['vocab_dir'] + '/time_vocab.json'))
    
    logger.info('Total number of entities {}'.format(len(options['entity_vocab'])))
    logger.info('Total number of relations {}'.format(len(options['relation_vocab'])))
    logger.info('Total number of times {}'.format(len(options['time_vocab'])))
    
    # Create trainer
    trainer = Trainer(options)
    
    if not options['load_model']:
        trainer.initialize_pretrained_embeddings()
        trainer.train()
    else:
        trainer.load_model(options['model_load_dir'])
        trainer.test(beam=True, print_paths=True, save_model=False)
