'''
    DiffNetLG: Diffusion Network with Local and Global Implicit Influence
    Based on: Song et al. 2021 (SIGIR) - "Social Recommendation with Implicit Social Influence"
    
    ACCURATE IMPLEMENTATION following paper equations:
    - Eq.1: Item embedding from users
    - Eq.2: Explicit social and interest influence  
    - Eq.3: Local Implicit via link prediction (embedding similarity)
    - Eq.4: Global Implicit via item popularity × cosine similarity
    - Eq.5: Combined influence with learnable λ
'''

import tensorflow as tf
import numpy as np

class diffnetlg():
    def __init__(self, conf):
        self.conf = conf
        self.supply_set = (
            'SOCIAL_NEIGHBORS_SPARSE_MATRIX',
            'CONSUMED_ITEMS_SPARSE_MATRIX',
            'ITEM_POPULARITY'  # For Global Implicit Influence (Eq.4)
        )
        self.K = 2  # Number of GCN layers (paper uses K=2)
        self.link_threshold = 0.9  # Threshold for link prediction in Eq.3 (Paper Section 3.3.1)

    def startConstructGraph(self):
        self.initializeNodes()
        self.constructTrainGraph()
        self.saveVariables()
        self.defineMap()

    def inputSupply(self, data_dict):
        # === Explicit Social Neighbors (S matrix) ===
        self.social_neighbors_indices_input = data_dict['SOCIAL_NEIGHBORS_INDICES_INPUT']
        self.social_neighbors_values_input = data_dict['SOCIAL_NEIGHBORS_VALUES_INPUT']

        # === User-Item Interactions (R matrix) ===
        self.consumed_items_indices_input = data_dict['CONSUMED_ITEMS_INDICES_INPUT']
        self.consumed_items_values_input = data_dict['CONSUMED_ITEMS_VALUES_INPUT']

        # === Item Popularity for Global Implicit (Eq.4) ===
        self.item_popularity = data_dict['ITEM_POPULARITY']

        # Prepare sparse matrix shapes
        self.social_neighbors_dense_shape = np.array([self.conf.num_users, self.conf.num_users]).astype(np.int64)
        self.consumed_items_dense_shape = np.array([self.conf.num_users, self.conf.num_items]).astype(np.int64)

        # === Create Sparse Tensors ===
        self.social_neighbors_sparse_matrix = tf.compat.v1.SparseTensor(
            indices=self.social_neighbors_indices_input, 
            values=self.social_neighbors_values_input,
            dense_shape=self.social_neighbors_dense_shape
        )
        
        self.consumed_items_sparse_matrix = tf.compat.v1.SparseTensor(
            indices=self.consumed_items_indices_input, 
            values=self.consumed_items_values_input,
            dense_shape=self.consumed_items_dense_shape
        )

    def convertDistribution(self, x):
        mean, var = tf.compat.v1.nn.moments(x, axes=[0, 1])
        y = (x - mean) * 0.2 / tf.compat.v1.sqrt(var)
        return y

    def initializeNodes(self):
        self.item_input = tf.compat.v1.placeholder("int32", [None, 1])
        self.user_input = tf.compat.v1.placeholder("int32", [None, 1])
        self.labels_input = tf.compat.v1.placeholder("float32", [None, 1])

        # === Free Embeddings (p_a, q_i) ===
        self.user_embedding = tf.compat.v1.Variable(
            tf.compat.v1.random_normal([self.conf.num_users, self.conf.dimension], stddev=0.01), 
            name='user_embedding'
        )
        self.item_embedding = tf.compat.v1.Variable(
            tf.compat.v1.random_normal([self.conf.num_items, self.conf.dimension], stddev=0.01), 
            name='item_embedding'
        )

        # === Feature Embeddings (x_a, y_i) from doc2vec ===
        self.user_review_vector_matrix = tf.compat.v1.constant(
            np.load(self.conf.user_review_vector_matrix), dtype=tf.compat.v1.float32
        )
        self.item_review_vector_matrix = tf.compat.v1.constant(
            np.load(self.conf.item_review_vector_matrix), dtype=tf.compat.v1.float32
        )
        
        # === Dimension Reduction Layer ===
        # === Dimension Reduction Layer ===
        self.reduce_dimension_layer = tf.keras.layers.Dense(
            self.conf.dimension, activation=tf.compat.v1.nn.sigmoid, name='reduce_dimension_layer'
        )

        # === Learnable λ for Eq.5 ===
        self.lambda_var = tf.compat.v1.Variable(
            tf.constant(0.5, dtype=tf.float32), name='lambda_param'
        )
        
        # === Item Popularity as TF constant ===
        self.item_pop_tensor = tf.compat.v1.constant(
            self.item_popularity, dtype=tf.float32, name='item_popularity'
        )

    def computeLocalImplicitInfluence_Eq3(self, user_embedding_k):
        """
        Eq.3: Local Implicit Influence via Link Prediction
        P(u_i^K, u_j^K) = 1 / (1 + exp(-(u_i^K)^T * u_j^K))
        
        Direct Implementation:
        1. Calculate Similarity Matrix S = U * U^T
        2. Calculate Probability P = \sigma(S)
        3. Identify links with threshold
        """
        # Normalize embeddings
        user_norm = tf.nn.l2_normalize(user_embedding_k, axis=1)  # [num_users, dim]
        
        # 1. Similarity Matrix (O(N^2))
        similarity = tf.matmul(user_norm, user_norm, transpose_b=True)  # [num_users, num_users]
        
        # 2. Link Probability
        link_prob = tf.nn.sigmoid(similarity)
        
        # Mask self-connections
        mask = 1.0 - tf.eye(self.conf.num_users)
        link_prob = link_prob * mask
        
        # 3. Apply Threshold (identify unobserved links)
        # "We set a threshold (0.9) of calculated probability to identify unobserved links"
        # Using ReLU for soft thresholding/masking
        implicit_weights = tf.nn.relu(link_prob - self.link_threshold)
        
        # Normalize weights (Row-wise)
        row_sum = tf.reduce_sum(implicit_weights, axis=1, keepdims=True) + 1e-8
        implicit_weights_norm = implicit_weights / row_sum
        
        # Aggregate neighbors
        local_implicit = tf.matmul(implicit_weights_norm, user_embedding_k)
        
        return local_implicit

    def computeGlobalImplicitInfluence_Eq4(self, user_embedding_k, item_embedding_k):
        """
        Eq.4: Global Implicit Influence
        τ_{ai}^{k+1} = pop_i × cos(u_a^k, v_i^k)
        q_{a-I}^{k+1} = Σ_{i∈N} τ_{ai}^{k+1} * v_i^k
        
        Direct Implementation:
        1. Calculate Cosine Similarity Matrix C = U * V^T
        2. Weight by Popularity: \tau = C * pop
        3. Aggregate: q = \tau * V
        """
        # Normalize for cosine similarity
        user_norm = tf.nn.l2_normalize(user_embedding_k, axis=1)  # [num_users, dim]
        item_norm = tf.nn.l2_normalize(item_embedding_k, axis=1)  # [num_items, dim]
        
        # 1. Cosine Similarity Matrix (O(N*M))
        # [num_users, dim] * [dim, num_items] -> [num_users, num_items]
        # Paper Eq.4: τ_{ai} = pop_i × cos(u_a, v_i)
        # NO ReLU - paper uses raw cosine similarity (can be negative)
        cosine_sim = tf.matmul(user_norm, item_norm, transpose_b=True)
        
        # 2. Weight by Item Popularity
        # item_pop: [num_items]
        # tau_{ai} = pop_i * cos(u_a, v_i)
        pop_weights = tf.reshape(self.item_pop_tensor, [1, -1])  # [1, num_items]
        tau = cosine_sim * pop_weights  # Broadcasts to [num_users, num_items]
        
        # Row normalize tau (Attention-like mechanism)
        tau_sum = tf.reduce_sum(tau, axis=1, keepdims=True) + 1e-8
        tau_normalized = tau / tau_sum
        
        # 3. Aggregate Item Embeddings
        # [num_users, num_items] * [num_items, dim] -> [num_users, dim]
        global_implicit = tf.matmul(tau_normalized, item_embedding_k)
        
        return global_implicit

    def constructTrainGraph(self):
        # ========================================
        # Step 1: FUSION LAYER (Section 3.2)
        # u_a^0 = p_a + x_a, v_i^0 = q_i + y_i
        # ========================================
        
        first_user_review_vector_matrix = self.convertDistribution(self.user_review_vector_matrix)
        first_item_review_vector_matrix = self.convertDistribution(self.item_review_vector_matrix)
        
        self.user_reduce_dim_vector_matrix = self.reduce_dimension_layer(first_user_review_vector_matrix)
        self.item_reduce_dim_vector_matrix = self.reduce_dimension_layer(first_item_review_vector_matrix)

        second_user_review_vector_matrix = self.convertDistribution(self.user_reduce_dim_vector_matrix)
        second_item_review_vector_matrix = self.convertDistribution(self.item_reduce_dim_vector_matrix)

        user_embedding_0 = self.user_embedding + second_user_review_vector_matrix
        item_embedding_0 = self.item_embedding + second_item_review_vector_matrix
        
        # Store all layer embeddings for final concatenation
        user_embeddings_all = [user_embedding_0]
        item_embeddings_all = [item_embedding_0]
        
        # Learnable λ bounded in [0, 1]
        lambda_bounded = tf.nn.sigmoid(self.lambda_var)
        
        # ========================================
        # Step 2: K-LAYER GCN DIFFUSION
        # ========================================
        
        current_user_embedding = user_embedding_0
        current_item_embedding = item_embedding_0
        
        for k in range(self.K):
            # --- Eq.1: Item embedding update ---
            # v_i^{k+1} = Σ η_{ia}^{k+1} u_a^k
            item_embedding_from_users = tf.compat.v1.sparse_tensor_dense_matmul(
                tf.sparse.transpose(self.consumed_items_sparse_matrix),
                current_user_embedding
            )
            
            # --- Eq.2: Explicit Social Influence ---
            # p_a^{k+1} = Σ α_{ab}^{k+1} u_b^k
            explicit_social_influence = tf.compat.v1.sparse_tensor_dense_matmul(
                self.social_neighbors_sparse_matrix, current_user_embedding
            )
            
            # --- Eq.2: Explicit Interest Influence ---
            # q_{a-E}^{k+1} = Σ β_{ai}^{k+1} v_i^k
            explicit_interest_influence = tf.compat.v1.sparse_tensor_dense_matmul(
                self.consumed_items_sparse_matrix, current_item_embedding
            )
            
            # --- Eq.3: Local Implicit Influence ---
            # P(u_i, u_j) = sigmoid(u_i^T u_j)
            local_implicit_influence = self.computeLocalImplicitInfluence_Eq3(current_user_embedding)
            
            # --- Eq.4: Global Implicit Influence ---
            # τ_{ai} = pop_i × cos(u_a, v_i)
            global_implicit_influence = self.computeGlobalImplicitInfluence_Eq4(
                current_user_embedding, current_item_embedding
            )
            
            # --- Eq.5: Combined Influence ---
            # q_a^{k+1} = λ * q_{a-E}^{k+1} + (1-λ) * q_{a-I}^{k+1}
            combined_social = lambda_bounded * explicit_social_influence + (1 - lambda_bounded) * local_implicit_influence
            combined_interest = lambda_bounded * explicit_interest_influence + (1 - lambda_bounded) * global_implicit_influence
            
            # Update embeddings
            # u_a^{k+1} = u_a^k + p_a^{k+1} + q_a^{k+1}
            next_user_embedding = current_user_embedding + combined_social + combined_interest
            
            # v_i^{k+1} = v_i^k + (from Eq.1)
            next_item_embedding = current_item_embedding + item_embedding_from_users
            
            user_embeddings_all.append(next_user_embedding)
            item_embeddings_all.append(next_item_embedding)
            
            current_user_embedding = next_user_embedding
            current_item_embedding = next_item_embedding
        
        # ========================================
        # Step 3: Final Embedding (sum of all layers)
        # u_a^f = u_a^0 + u_a^1 + ... + u_a^K
        # ========================================
        
        self.final_user_embedding = sum(user_embeddings_all)
        self.final_item_embedding = sum(item_embeddings_all)
        
        # ========================================
        # Step 4: Prediction (Eq.6)
        # r_ai = (u_a^f)^T * v_i^f
        # ========================================
        
        latest_user_latent = tf.compat.v1.gather_nd(self.final_user_embedding, self.user_input)
        latest_item_latent = tf.compat.v1.gather_nd(self.final_item_embedding, self.item_input)
        
        predict_vector = tf.compat.v1.multiply(latest_user_latent, latest_item_latent)
        
        self.prediction = tf.compat.v1.sigmoid(tf.compat.v1.reduce_sum(predict_vector, 1, keepdims=True))

        # ========================================
        # Step 5: Loss Function
        # ========================================
        
        self.loss = tf.compat.v1.nn.l2_loss(self.labels_input - self.prediction)
        self.opt_loss = tf.compat.v1.nn.l2_loss(self.labels_input - self.prediction)
        self.opt = tf.compat.v1.train.AdamOptimizer(self.conf.learning_rate).minimize(self.opt_loss)
        self.init = tf.compat.v1.global_variables_initializer()
        
        self.lambda_value = lambda_bounded

    def saveVariables(self):
        variables_dict = {}
        variables_dict[self.user_embedding.op.name] = self.user_embedding
        variables_dict[self.item_embedding.op.name] = self.item_embedding
        variables_dict[self.lambda_var.op.name] = self.lambda_var

        for v in self.reduce_dimension_layer.variables:
            variables_dict[v.name] = v
                
        self.saver = tf.compat.v1.train.Saver(variables_dict)
    
    def defineMap(self):
        map_dict = {}
        map_dict['train'] = {
            self.user_input: 'USER_LIST', 
            self.item_input: 'ITEM_LIST', 
            self.labels_input: 'LABEL_LIST'
        }
        
        map_dict['val'] = {
            self.user_input: 'USER_LIST', 
            self.item_input: 'ITEM_LIST', 
            self.labels_input: 'LABEL_LIST'
        }

        map_dict['test'] = {
            self.user_input: 'USER_LIST', 
            self.item_input: 'ITEM_LIST', 
            self.labels_input: 'LABEL_LIST'
        }

        map_dict['eva'] = {
            self.user_input: 'EVA_USER_LIST', 
            self.item_input: 'EVA_ITEM_LIST'
        }

        map_dict['out'] = {
            'train': self.loss,
            'val': self.loss,
            'test': self.loss,
            'eva': self.prediction,
            'lambda': self.lambda_value
        }

        self.map_dict = map_dict
