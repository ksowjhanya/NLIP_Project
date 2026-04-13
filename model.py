import torch
import torch.nn as nn

class LipNet(nn.Module):
    def __init__(self, input_dim=80, hidden_dim=128, num_classes=4):
        super(LipNet, self).__init__()
        
        # 1. Temporal Convolutional Layer 
        # This looks at small "windows" of frames to see quick lip twitches
        self.conv1d = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        
        # 2. Bidirectional LSTM
        # This processes the whole 2-second sequence forward AND backward
        # batch_first=True means our data is shaped [Batch, Frames, Features]
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_dim, 
                            num_layers=2, batch_first=True, bidirectional=True)
        
        # 3. Fully Connected (Output) Layer
        # Takes the LSTM results and picks the most likely word (Water, Pain, or Help)
        self.fc = nn.Linear(hidden_dim * 2, num_classes) 
def forward(self, x):
    # x shape: [Batch, Frames, Features]
    x = x.transpose(1, 2) 
    x = torch.relu(self.conv1d(x))
    x = x.transpose(1, 2) 
    
    lstm_out, _ = self.lstm(x)
    
    # GLOBAL MAX POOLING: Pick the strongest "signal" from any frame
    # This ensures that even if the "P" in POLICE happened in the middle, 
    # the model still catches it.
    out, _ = torch.max(lstm_out, dim=1) 
    
    logits = self.fc(out)
    return logits