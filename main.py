import numpy as np
import pretty_midi
from abc import ABC, abstractmethod
import pandas as pd
import os
import argparse
import time

def Softmax(x):
    max_x = np.max(x, axis=1, keepdims=True)
    exps = np.exp(x - max_x)
    sum_exps = np.sum(exps, axis=1, keepdims=True)
    probabilities = exps / np.maximum(sum_exps, 1e-12)
    return probabilities

def Relu(x):
    return np.maximum(0.0, x)

def derivative_RELu(x):
    return (x > 0).astype(float)


class Adam:
    """Adaptive Moment Estimation (Adam) optimizer for NumPy layers."""
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, param, grad, name):
        if name not in self.m:
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)
        self.t += 1
        # Gradient clipping to prevent numerical instability
        grad_clipped = np.clip(grad, -5.0, 5.0)
        self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad_clipped
        self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad_clipped ** 2)

        m_hat = self.m[name] / (1.0 - self.beta1 ** self.t)
        v_hat = self.v[name] / (1.0 - self.beta2 ** self.t)

        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return param


class Layer(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def forward(self, input) -> np.ndarray:
        pass

    @abstractmethod
    def backward(self, later_layer_d) -> np.ndarray:
        pass


class Relu_layer(Layer):
    def __init__(self, input_dim_size, output_size):
        # He normal initialization
        std = np.sqrt(2.0 / input_dim_size)
        self.weights = np.random.randn(input_dim_size, output_size) * std
        self.bias = np.zeros((1, output_size))

    def forward(self, input) -> np.ndarray:
        self.input = input
        self.z = input @ self.weights + self.bias
        self.output = Relu(self.z)
        return self.output

    def backward(self, later_layer_d) -> np.ndarray:
        # Fixed: element-wise multiplication
        dZ = later_layer_d * derivative_RELu(self.z)
        self.dW = self.input.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.weights.T
        return dX

    def update_params(self, optimizer, prefix="relu"):
        self.weights = optimizer.step(self.weights, self.dW, f"{prefix}_w")
        self.bias = optimizer.step(self.bias, self.db, f"{prefix}_b")


class Leaky_Relu_layer(Layer): 
    def __init__(self, input_dim_size, output_size, alpha=0.01):
        # He initialization for Leaky ReLU
        std = np.sqrt(2.0 / (input_dim_size * (1.0 + alpha**2)))
        self.weights = np.random.randn(input_dim_size, output_size) * std
        self.bias = np.zeros((1, output_size))
        self.alpha = alpha

    def forward(self, input) -> np.ndarray:
        self.input = input
        self.z = self.input @ self.weights + self.bias
        self.output = np.where(self.z > 0, self.z, self.z * self.alpha)
        return self.output

    def backward(self, later_layer_d) -> np.ndarray:
        d_leaky_relu = np.where(self.z > 0, 1.0, self.alpha)
        dZ = later_layer_d * d_leaky_relu 
        self.dW = self.input.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.weights.T
        return dX

    def update_params(self, optimizer, prefix="leaky"):
        self.weights = optimizer.step(self.weights, self.dW, f"{prefix}_w")
        self.bias = optimizer.step(self.bias, self.db, f"{prefix}_b")


class Attention(Layer):
    def __init__(self, input_dim, embedded_word_vector_dimension):
        self.scale = 1.0 / np.sqrt(embedded_word_vector_dimension)
        std = np.sqrt(2.0 / (input_dim + embedded_word_vector_dimension))
        self.W_query = np.random.randn(input_dim, embedded_word_vector_dimension) * std
        self.W_key = np.random.randn(input_dim, embedded_word_vector_dimension) * std
        self.W_value = np.random.randn(input_dim, embedded_word_vector_dimension) * std

    def forward(self, input):
        self.X = input
        self.Q = np.dot(input, self.W_query)
        self.K = np.dot(input, self.W_key)
        self.V = np.dot(input, self.W_value)

        # Scaled raw attention scores
        self.scores = np.dot(self.Q, self.K.T) * self.scale

        # Causal mask for music generation
        seq_length = self.scores.shape[0]
        mask = np.triu(np.full((seq_length, seq_length), -np.inf), k=1)
        self.scores = self.scores + mask

        self.attention_weights = Softmax(self.scores)
        attention_output = np.dot(self.attention_weights, self.V)
        return attention_output

    def backward(self, d_out):
        dV = np.dot(self.attention_weights.T, d_out)
        dA = np.dot(d_out, self.V.T)

        dS = self.attention_weights * (dA - np.sum(self.attention_weights * dA, axis=-1, keepdims=True))
        dS = dS * self.scale

        dQ = np.dot(dS, self.K)
        # CRITICAL FIX: dS.T is mathematically required for dK (transpose of scores = Q @ K.T)
        dK = np.dot(dS.T, self.Q)

        self.dW_query = np.dot(self.X.T, dQ)
        self.dW_key = np.dot(self.X.T, dK)
        self.dW_value = np.dot(self.X.T, dV)

        dX = np.dot(dQ, self.W_query.T) + np.dot(dK, self.W_key.T) + np.dot(dV, self.W_value.T)
        return dX

    def update_params(self, optimizer, prefix="l1"):
        self.W_query = optimizer.step(self.W_query, self.dW_query, f"{prefix}_Wq")
        self.W_key = optimizer.step(self.W_key, self.dW_key, f"{prefix}_Wk")
        self.W_value = optimizer.step(self.W_value, self.dW_value, f"{prefix}_Wv")


def create_training_dataset(midi_paths, sequence_length=50, sampling_frequency=10):
    all_X = []
    all_Y = []

    print(f"Processing {len(midi_paths)} MIDI files into training chunks...")

    for i, path in enumerate(midi_paths):
        try:
            midi_data = pretty_midi.PrettyMIDI(path)
            piano_roll = midi_data.get_piano_roll(fs=sampling_frequency)
            sequence_matrix = (piano_roll.T > 0).astype(float)

            if len(sequence_matrix) <= sequence_length + 1:
                continue

            for j in range(0, len(sequence_matrix) - sequence_length - 1, 5):
                chunk_X = sequence_matrix[j : j + sequence_length]
                chunk_Y = sequence_matrix[j + 1 : j + sequence_length + 1]

                all_X.append(chunk_X)
                all_Y.append(chunk_Y)

            if (i + 1) % 5 == 0 or (i + 1) == len(midi_paths):
                print(f"Processed {i + 1}/{len(midi_paths)} songs...")

        except Exception as e:
            print(f"Warning: Skipped {path} due to error: {e}")
            continue

    final_X = np.array(all_X)
    final_Y = np.array(all_Y)

    print(f"\nDataset complete!")
    print(f"Total training sequences (X shape): {final_X.shape}")
    print(f"Total target sequences (Y shape): {final_Y.shape}")

    return final_X, final_Y


class Model():
    def __init__(self, lr=0.001):
        self.l1 = Attention(128, 64) 
        self.l2 = Leaky_Relu_layer(64, 128)
        self.l3 = Leaky_Relu_layer(128, 128)
        self.l4 = Leaky_Relu_layer(128, 128)
        self.optimizer = Adam(lr=lr)

    def forward(self, input):
        l1_out = self.l1.forward(input)
        l2_out = self.l2.forward(l1_out)
        l3_out = self.l3.forward(l2_out)
        l4_out = self.l4.forward(l3_out)
        return l4_out

    def backprop(self, d_loss):
        l4_out = self.l4.backward(d_loss)
        l3_out = self.l3.backward(l4_out)
        l2_out = self.l2.backward(l3_out)
        self.l1.backward(l2_out)

        # Update layer parameters via Adam optimizer
        self.l4.update_params(self.optimizer, "l4")
        self.l3.update_params(self.optimizer, "l3")
        self.l2.update_params(self.optimizer, "l2")
        self.l1.update_params(self.optimizer, "l1")

    def calculate_loss(self, prediction, answer):
        loss = np.mean((prediction - answer)**2)
        # Gradient normalized by sequence length
        d_loss = 2.0 * (prediction - answer) / prediction.shape[0]
        return loss, d_loss

    def train(self, num_epoch, x_train, y_train, save_path="music_model_weights.npz"):
        epoch_loss = np.zeros(num_epoch)
        n_samples = x_train.shape[0]

        print(f"\nStarting training loop for {num_epoch} epochs on {n_samples} sequences...")
        print(f"Optimizer: Adam (lr={self.optimizer.lr}) | Save path: '{save_path}'")
        print("Press Ctrl+C at any time to stop early and save weights.\n")

        try:
            for i in range(num_epoch):
                start_time = time.time()
                # Shuffle data each epoch for better generalization
                indices = np.random.permutation(n_samples)

                for step, idx in enumerate(indices):
                    prediction = self.forward(x_train[idx])
                    loss, d_loss = self.calculate_loss(prediction, y_train[idx])
                    self.backprop(d_loss)
                    epoch_loss[i] += loss

                    if (step + 1) % 500 == 0 or (step + 1) == n_samples:
                        avg_so_far = epoch_loss[i] / (step + 1)
                        print(f"  Epoch {i+1}/{num_epoch} | Step {step+1}/{n_samples} | Running Loss: {avg_so_far:.6f}", end="\r")

                elapsed = time.time() - start_time
                avg_loss = epoch_loss[i] / n_samples
                print(f"Epoch {i+1:2d}/{num_epoch} | Loss: {avg_loss:.6f} | Time: {elapsed:.2f}s" + " " * 20)

        except KeyboardInterrupt:
            print("\nTraining interrupted by user (Ctrl+C).")

        finally:
            self.save_weights(save_path)

    def save_weights(self, filename="music_model_weights.npz"):
        print(f"\nSaving model weights to '{filename}'...")
        np.savez(filename,
                 l1_Wq=self.l1.W_query, l1_Wk=self.l1.W_key, l1_Wv=self.l1.W_value,
                 l2_w=self.l2.weights,  l2_b=self.l2.bias,
                 l3_w=self.l3.weights,  l3_b=self.l3.bias,
                 l4_w=self.l4.weights,  l4_b=self.l4.bias)
        print("Weights saved successfully!")

    def load_weights(self, filename="music_model_weights.npz"):
        print(f"Loading weights from '{filename}'...")
        try:
            data = np.load(filename)
            self.l1.W_query = data['l1_Wq']
            self.l1.W_key   = data['l1_Wk']
            self.l1.W_value = data['l1_Wv']
            self.l2.weights = data['l2_w']
            self.l2.bias    = data['l2_b']
            self.l3.weights = data['l3_w']
            self.l3.bias    = data['l3_b']
            self.l4.weights = data['l4_w']
            self.l4.bias    = data['l4_b']
            print("Weights loaded successfully!")
        except FileNotFoundError:
            print(f"File '{filename}' not found. Initialized with fresh weights.")


def main():
    parser = argparse.ArgumentParser(description="Train NumPy Attention Music Generator.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs. Default: 5")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate. Default: 0.001")
    parser.add_argument("--songs", type=int, default=10, help="Number of MIDI songs to load from dataset. Default: 10")
    parser.add_argument("--weights", type=str, default="music_model_weights.npz", help="Weights save/load path.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing weights file if present.")
    args = parser.parse_args()

    base_dir = "maestro_midi_data/maestro-v3.0.0"
    csv_path = os.path.join(base_dir, "maestro-v3.0.0.csv")

    if not os.path.exists(csv_path):
        print(f"Metadata file '{csv_path}' not found. Please ensure maestro dataset is downloaded.")
        return

    print("Reading CSV metadata...")
    df = pd.read_csv(csv_path)

    midi_paths = []
    for relative_path in df['midi_filename']:
        full_path = os.path.join(base_dir, relative_path)
        if os.path.exists(full_path):
            midi_paths.append(full_path)

    print(f"Found {len(midi_paths)} valid file paths from CSV.")
    training_batch = midi_paths[:args.songs]

    x_train, y_train = create_training_dataset(training_batch)

    my_network = Model(lr=args.lr)

    if args.resume and os.path.exists(args.weights):
        my_network.load_weights(args.weights)

    my_network.train(num_epoch=args.epochs, x_train=x_train, y_train=y_train, save_path=args.weights)


if __name__ == "__main__":
    main()
