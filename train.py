import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from model import LipNet # This uses the model.py we discussed earlier

# 1. Load and Preprocess Data
# Updated Load and Preprocess Data with Feature Scaling
def load_and_pad(word_list, max_len=60):
    final_x = []
    final_y = []
    
    for idx, word in enumerate(word_list):
        data = np.load(f"{word}.npy", allow_pickle=True)
        for sample in data:
            # --- NEW SCALING LOGIC START ---
            scaled_sample = []
            for frame in sample:
                # Reshape to [40, 2] to calculate width
                pts = frame.reshape(40, 2)
                center = pts.mean(axis=0)
                
                # Use indices 0 and 10 (approximate corners of the mouth)
                width = np.linalg.norm(pts[0] - pts[10])
                
                # Normalize: Subtract center and divide by mouth width
                # 1e-6 prevents "Division by Zero" errors
                scaled_pts = (pts - center) / (width + 1e-6)
                # Inside your processing loop (Train & Inference)
# Instead of: final_x.append(scaled_pts.flatten())
# Use:
                diff = scaled_pts - previous_frame_pts # Movement since last frame
                final_x.append(np.hstack([scaled_pts.flatten(), diff.flatten()]))
            
            sample = np.array(scaled_sample)
            # --- NEW SCALING LOGIC END ---

            # Padding logic
            if len(sample) > max_len:
                sample = sample[:max_len]
            else:
                padding = np.zeros((max_len - len(sample), 80)) 
                sample = np.vstack((sample, padding))
            
            final_x.append(sample)
            final_y.append(idx)
            
    return torch.FloatTensor(np.array(final_x)), torch.LongTensor(np.array(final_y))
# 2. Training Loop
def train():
    words = ["FIRE","POLICE", "IDLE", "HELP"]
    X, y = load_and_pad(words)
    
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    model = LipNet(input_dim=80, num_classes=len(words))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    print("Starting Training...")
    for epoch in range(50): # 50 passes through the data
        total_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch [{epoch+1}/50], Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "lip_model.pth")
    print("Model saved as lip_model.pth!")

if __name__ == "__main__":
    train()