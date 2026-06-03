import numpy as np
import pretty_midi
from abc import ABC, abstractmethod
   
import pandas as pd
import os

learning_rate = 0.01

def Softmax(x):
    max_x = np.max(x, axis=1, keepdims=True)
    exps = np.exp(x - max_x)
    sum_exps = np.sum(exps, axis=1, keepdims=True)
    probabilities = exps / sum_exps
    return probabilities

def Relu(x):
    x = np.max(0,x)
    return x

def derivative_RELu(x):
    return (x > 0).astype(float)


class Layer():
    def __init__(self):
        pass
    @abstractmethod
    def forward(self, input) -> np.array:
        # should output the modified input 
        pass
    
    @abstractmethod
    def backward(self, later_layer_d) -> np.array:
        # should return the previous layer gradient
        pass

class Relu_layer(Layer):
    def __init__(self, input_dim_size, output_size):
        self.weights = np.random.rand(input_dim_size, output_size)*0.01
        self.bias = np.random.rand(1,output_size)*0.01

    def forward(self, input) -> np.array:
        self.input = input
        self.z = input @ self.weights +self.bias
        self.output = Relu(self.z)
        return self.output
    
    def backward(self, later_layer_d) -> np.array:
        # should return the previous layer gradient
        dZ = later_layer_d @ derivative_RELu(self.z)
        dW = self.input.T @ dZ
        db = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.weights.T

        self.weights -= learning_rate*dW
        self.bias -= learning_rate*db
        return dX

# Assuming Layer is a base class defined elsewhere
class Leaky_Relu_layer(Layer): 
    def __init__(self, input_dim_size, output_size, alpha=0.01):
        self.weights = np.random.rand(input_dim_size, output_size) * 0.01
        self.bias = np.random.rand(1, output_size) * 0.01
        self.alpha = alpha # The "leak" multiplier for negative values

    def forward(self, input) -> np.array:
        self.input = input
        self.z = self.input @ self.weights + self.bias
        
        # Leaky ReLU Activation
        # np.where(condition, true_value, false_value)
        self.output = np.where(self.z > 0, self.z, self.z * self.alpha)
        return self.output

    def backward(self, later_layer_d) -> np.array:
        # 1. Derivative of Leaky ReLU: 1 if z > 0, else alpha
        d_leaky_relu = np.where(self.z > 0, 1, self.alpha)
        
        # 2. Backpropagate through activation 
        # CRITICAL FIX: This MUST be element-wise multiplication (*), not matrix multiplication (@)
        dZ = later_layer_d * d_leaky_relu 
        
        # 3. Calculate gradients
        dW = self.input.T @ dZ
        db = np.sum(dZ, axis=0, keepdims=True)        
        
        self.weights -= learning_rate*dW
        self.bias -= learning_rate*db
        # 4. Gradient to pass to the previous layer
        dX = dZ @ self.weights.T
        return dX

class Attention(Layer):
    def __init__(self, input_dim, embedded_word_vector_dimension):
        # We need input_dim and output_dim to initialize weight matrices properly
        self.W_query = np.random.randn(input_dim, embedded_word_vector_dimension) * 0.01
        self.W_key = np.random.randn(input_dim, embedded_word_vector_dimension) * 0.01
        self.W_value = np.random.randn(input_dim, embedded_word_vector_dimension) * 0.01
    

    def forward(self, input):
        self.X = input
        self.Q = np.dot(input, self.W_query)
        self.K = np.dot(input, self.W_key)
        self.V = np.dot(input, self.W_value)
        
        
        # Calculate raw attention scores
        self.scores = np.dot(self.Q, self.K.T)
        
        # --- THE CAUSAL MASK FOR MUSIC GENERATION ---
        seq_length = self.scores.shape[0]
        # Create a matrix of -infinity above the diagonal
        mask = np.triu(np.full((seq_length, seq_length), -np.inf), k=1)
        # Add the mask to the scores (so future notes become -infinity)
        self.scores = self.scores + mask
        # --------------------------------------------
        self.attention_weights = Softmax(self.scores)
        attention_output = np.dot(self.attention_weights, self.V)
        return attention_output
    

    def backward(self, d_out):
        dV = np.dot(self.attention_weights.T, d_out)
        # the last layer derivative
        dA = np.dot(d_out, self.V.T)
        
        dS = self.attention_weights * (dA - np.sum(self.attention_weights * dA, axis=-1, keepdims=True))

        dQ = np.dot(dS, self.K)
        dK = np.dot(dS, self.Q)

        dW_query = np.dot(self.X.T, dQ)
        dW_key = np.dot(self.X.T, dK)
        dW_value = np.dot(self.X.T, dV)
    
        self.W_key  -=learning_rate*dW_key
        self.W_query -=learning_rate*dW_query
        self.W_value -=learning_rate*dW_value

        #gradient for earlier level
        dX = np.dot(dQ, self.W_query.T) + np.dot(dK, self.W_key.T) + np.dot(dV, self.W_value.T)
        return dX




def create_training_dataset(midi_paths, sequence_length=50, sampling_frequency=10):
    all_X = []
    all_Y = []
    
    print(f"Processing {len(midi_paths)} MIDI files into training chunks...")
    
    for i, path in enumerate(midi_paths):
        try:
            # 1. Load the MIDI file
            midi_data = pretty_midi.PrettyMIDI(path)
            
            # 2. Get the piano roll
            piano_roll = midi_data.get_piano_roll(fs=sampling_frequency)
            
            # 3. Transpose to [Time steps, 128 notes] and convert to binary
            sequence_matrix = (piano_roll.T > 0).astype(float)
            
            # If the song is shorter than our sequence length, skip it
            if len(sequence_matrix) <= sequence_length + 1:
                continue
            
            # 4. Slice the song into overlapping windows
            for j in range(0, len(sequence_matrix) - sequence_length - 1, 5):
                chunk_X = sequence_matrix[j : j + sequence_length]
                chunk_Y = sequence_matrix[j + 1 : j + sequence_length + 1]
                
                all_X.append(chunk_X)
                all_Y.append(chunk_Y)
            
            # Print a progress update every 10 songs
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(midi_paths)} songs...")
                
        except Exception as e:
            # If a file is corrupted, print a warning and just move to the next one
            print(f"Warning: Skipped {path} due to error: {e}")
            continue
            
    # 5. Convert the massive lists into NumPy arrays for your model
    final_X = np.array(all_X)
    final_Y = np.array(all_Y)
    
    print(f"\nDataset complete!")
    print(f"Total training sequences (X shape): {final_X.shape}")
    print(f"Total target sequences (Y shape): {final_Y.shape}")
    
    return final_X, final_Y



class Model():
    def __init__(self):
        # Input is now 128 (MIDI notes). Let's embed it to a hidden size of 64
        self.l1 = Attention(128, 64) 
        self.l2 = Leaky_Relu_layer(64, 128)
        self.l3 = Leaky_Relu_layer(128, 128)
        # The final layer MUST output 128 to match the keys on the piano roll
        self.l4 = Leaky_Relu_layer(128, 128)

    def forward(self, input):
        l1_out = self.l1.forward(input)
        l2_out = self.l2.forward(l1_out)
        l3_out = self.l3.forward(l2_out)
        l4_out = self.l4.forward(l3_out)
    
        return l4_out
    
    def backprop(self, loss):
        l4_out = self.l4.backward(loss)
        l3_out = self.l3.backward(l4_out)
        l2_out = self.l2.backward(l3_out)
        self.l1.backward(l2_out)
    
    def calculate_loss(self, prediction, answer):
        loss = np.mean((prediction - answer)**2)
        # Added the standard * 2 for the MSE derivative
        d_loss = 2 * (prediction - answer) / answer.size 
        return loss, d_loss
        
    
    def train(self, num_epoch, x_train, y_train):
        epoch_loss = np.zeros(num_epoch)
        
        try:
            for i in range(num_epoch):    
                for n in range(x_train.shape[0]):
                    prediction = self.forward(x_train[n])
                    loss, d_loss = self.calculate_loss(prediction, y_train[n])
                    self.backprop(d_loss)
                    epoch_loss[i] += loss
                
                # Fixed the print statement to use [i]
                if i % 10 == 0:
                    print(f"Epoch {i} | Loss: {epoch_loss[i] / x_train.shape[0]:.6f}")
                    
        except KeyboardInterrupt:
            # This catches the Ctrl+C command
            print("\nTraining forcefully interrupted by user (Ctrl+C).")
            
        finally:
            # The 'finally' block ensures this runs no matter what—whether 
            # the loop finishes all epochs, or if you hit Ctrl+C!
            self.save_weights()
    

    def save_weights(self, filename="music_model_weights.npz"):
        print(f"\nSaving model weights to '{filename}'...")
        # Pack all the weights and biases into a single compressed dictionary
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
            print(f"File {filename} not found. Starting with random weights.")
        

         

# 1. Define the base directory where the CSV and the year folders live
base_dir = "maestro_midi_data/maestro-v3.0.0"
csv_path = os.path.join(base_dir, "maestro-v3.0.0.csv")

# 2. Read the CSV
print("Reading CSV metadata...")
df = pd.read_csv(csv_path)

# 3. Create the list of actual file paths by combining the base_dir with the CSV column
midi_paths = []
for relative_path in df['midi_filename']:
    # This safely connects "maestro_midi_data/maestro-v3.0.0" + "2004/song_name.midi"
    full_path = os.path.join(base_dir, relative_path)
    midi_paths.append(full_path)

print(f"Successfully loaded {len(midi_paths)} file paths from the CSV.")

# 4. Grab a small batch to test so your RAM doesn't crash (let's start with 10 songs)
training_batch = midi_paths[:10]

# 5. Pass the LIST to your function
x_train, y_train = create_training_dataset(training_batch)

# # 6. Initialize and train!
my_network = Model()

# OPTIONAL: Try to load existing weights if you trained previously
# my_network.load_weights()

print("\nStarting training loop... (Press Ctrl+C to stop and save early)")
my_network.train(num_epoch=1, x_train=x_train, y_train=y_train)

        


        

