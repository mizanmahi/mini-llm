import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import random
from collections import Counter

# 1. TOKENIZER - Converts text to numbers and back
class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        
    def build_vocab(self, texts):
        """Build vocabulary from training texts"""
        # Count all words
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Add special tokens
        self.word_to_id = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
        
        # Add most common words
        for word, count in word_counts.most_common(1000):  # Limit vocab size
            if word not in self.word_to_id:
                self.word_to_id[word] = len(self.word_to_id)
        
        # Create reverse mapping
        self.id_to_word = {id: word for word, id in self.word_to_id.items()}
        self.vocab_size = len(self.word_to_id)
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text):
        """Convert text to token IDs"""
        words = text.lower().split()
        return [self.word_to_id.get(word, self.word_to_id["<UNK>"]) for word in words]
    
    def decode(self, token_ids):
        """Convert token IDs back to text"""
        words = [self.id_to_word.get(id, "<UNK>") for id in token_ids]
        return " ".join(words)

# 2. POSITIONAL ENCODING - Helps model understand word order
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        
        # Create positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # Use sine and cosine functions
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# 3. ATTENTION MECHANISM - The core of transformer
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        batch_size, seq_len = x.size(0), x.size(1)
        
        # Create Q, K, V matrices
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Transpose for attention computation
        Q = Q.transpose(1, 2)  # (batch, heads, seq_len, head_dim)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask (can't look at future tokens)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(attention_weights, V)
        
        # Reshape and apply output projection
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.output(out)

# 4. TRANSFORMER BLOCK
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Feed forward with residual connection
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        
        return x

# 5. COMPLETE LLM MODEL
class MiniLLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=8, num_layers=4, ff_dim=512, max_len=1000):
        super().__init__()
        self.d_model = d_model
        
        # Token embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        
        # Output layer
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        
    def create_causal_mask(self, seq_len):
        """Create mask to prevent looking at future tokens"""
        mask = torch.tril(torch.ones(seq_len, seq_len))
        return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions
    
    def forward(self, x):
        seq_len = x.size(1)
        
        # Token embeddings + positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Create causal mask
        mask = self.create_causal_mask(seq_len)
        if x.is_cuda:
            mask = mask.cuda()
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Final layer norm and output projection
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits

# 6. TRAINING FUNCTIONS
def prepare_data(texts, tokenizer, max_len=50):
    """Prepare training data"""
    data = []
    for text in texts:
        tokens = tokenizer.encode(text)
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        
        # Create input/target pairs for next-token prediction
        if len(tokens) > 1:
            input_ids = tokens[:-1]
            target_ids = tokens[1:]
            
            # Pad if necessary
            while len(input_ids) < max_len - 1:
                input_ids.append(tokenizer.word_to_id["<PAD>"])
                target_ids.append(tokenizer.word_to_id["<PAD>"])
            
            data.append((input_ids, target_ids))
    
    return data

def train_model(model, data, tokenizer, epochs=10, lr=0.001):
    """Train the model"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.word_to_id["<PAD>"])
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        random.shuffle(data)
        
        for batch_idx, (input_ids, target_ids) in enumerate(data):
            input_tensor = torch.tensor([input_ids], dtype=torch.long)
            target_tensor = torch.tensor([target_ids], dtype=torch.long)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(input_tensor)
            loss = criterion(logits.view(-1, logits.size(-1)), target_tensor.view(-1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(data)
        print(f"Epoch {epoch+1} completed. Average loss: {avg_loss:.4f}\n")

def generate_text(model, tokenizer, prompt, max_length=50, temperature=1.0):
    """Generate text from the model"""
    model.eval()
    
    # Encode the prompt
    input_ids = tokenizer.encode(prompt)
    
    with torch.no_grad():
        for _ in range(max_length):
            # Prepare input
            input_tensor = torch.tensor([input_ids], dtype=torch.long)
            
            # Get model predictions
            logits = model(input_tensor)
            
            # Get logits for the last token and apply temperature
            last_logits = logits[0, -1, :] / temperature
            
            # Sample from the distribution
            probs = F.softmax(last_logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            
            # Add to sequence
            input_ids.append(next_token)
            
            # Stop if we hit end token or max length
            if next_token == tokenizer.word_to_id.get("<END>", -1):
                break
    
    return tokenizer.decode(input_ids)

# 7. MAIN TRAINING SCRIPT
def main():
    # Sample training data (you can replace with your own!)
    training_texts = [
        "the cat sat on the mat",
        "dogs are loyal pets",
        "the sun shines bright",
        "birds fly in the sky",
        "fish swim in the ocean",
        "flowers bloom in spring",
        "rain falls from clouds",
        "snow is white and cold",
        "trees grow tall and strong",
        "the moon glows at night",
        "stars twinkle in darkness",
        "wind blows through leaves",
        "rivers flow to the sea",
        "mountains reach the sky",
        "valleys lie between hills"
    ]
    
    print("Building vocabulary...")
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(training_texts)
    
    print("Preparing training data...")
    train_data = prepare_data(training_texts, tokenizer)
    print(f"Training samples: {len(train_data)}")
    
    print("Creating model...")
    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=64,      # Smaller for demo
        num_heads=4,
        num_layers=2,
        ff_dim=128,
        max_len=100
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\nStarting training...")
    train_model(model, train_data, tokenizer, epochs=20, lr=0.001)
    
    print("\nTraining complete! Testing generation...")
    
    # Test generation
    test_prompts = ["the cat", "dogs are", "the sun"]
    
    for prompt in test_prompts:
        generated = generate_text(model, tokenizer, prompt, max_length=10, temperature=0.8)
        print(f"Prompt: '{prompt}' -> Generated: '{generated}'")

if __name__ == "__main__":
    main()