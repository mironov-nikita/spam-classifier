import os
import pickle
import pandas as pd

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


# const paths
CHECKPOINT_PATH = "spamclassifier1.pt"
VECTORIZER_PATH = "vectorizer1.pkl"

# URL to data
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

# loading data from the URL
df = pd.read_csv(URL, sep='\t', header=None, names=['answer', 'text'])
df['answer'] = df['answer'].map({'ham': 0, 'spam': 1})
print(df['answer'].value_counts(normalize=True)) # 0 = 0.865937  1 =  0.134063


# spliting data into 3 parts (train 80%, validation 10% and test 10%)
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=67, stratify=df['answer']
)

val_df, test_df = train_test_split(
    test_df, test_size=0.5, random_state=67, stratify=test_df['answer']
)


# vectorizer (input to tokens)
vectorizer = TfidfVectorizer(
    max_features=2500,
    stop_words='english'
)

# loading vectorizer (it must be the same one the saved model was trained with)
if os.path.exists(VECTORIZER_PATH):
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    X_train = vectorizer.transform(train_df['text']).todense()
else:
    X_train = vectorizer.fit_transform(train_df['text']).todense()
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

X_val = vectorizer.transform(val_df['text']).todense()
X_test = vectorizer.transform(test_df['text']).todense()

Y_train = train_df['answer'].values
Y_val = val_df['answer'].values
Y_test = test_df['answer'].values


# dataset item class
class SpamDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32, requires_grad=False)
        self.Y = torch.tensor(Y, dtype=torch.float32, requires_grad=False).unsqueeze(1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):
        return self.X[index], self.Y[index]



# data loaders 
train_dataset = SpamDataset(X_train, Y_train)
val_dataset = SpamDataset(X_val, Y_val)
test_dataset = SpamDataset(X_test, Y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# model class
class SpamClassifierModel(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        
        self.layer1 = nn.Linear(in_dim, 128)
        self.drop1 = nn.Dropout(0.2)
        self.layer2 = nn.Linear(128, 32)
        self.drop2 = nn.Dropout(0.1)
        self.layer3 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = F.relu(x)
        x = self.drop1(x)
        x = self.layer2(x)
        x = F.relu(x)
        x = self.drop2(x)
        x = self.layer3(x)
        return x

   

model = SpamClassifierModel(in_dim=X_train.shape[1])


# loss function and opimizer
loss_function = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# loading weights (if they exist)
if os.path.exists(CHECKPOINT_PATH):
    model.load_state_dict(torch.load(CHECKPOINT_PATH))


# train and validation 
def train_and_validation(count_of_epochs) -> None:
    best_val_loss = float('inf')

    for epoch in range(count_of_epochs):
        model.train()
        train_loss = 0.0

        for X_batch, Y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = loss_function(predictions, Y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval() 
        val_loss = 0.0

        with torch.no_grad():  
            for X_batch, y_batch in val_loader:
                predictions = model(X_batch)
                loss = loss_function(predictions, y_batch)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(
            f"Epoch [{epoch+1}/{count_of_epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )   
       
# function to check text (returns probability as a float number)
def check_test(text) -> float:
    model.eval()
    tokens = vectorizer.transform([text]).todense()
    token_tensor = torch.tensor(tokens, dtype=torch.float32)
    
    with torch.no_grad():
        predictions = model(token_tensor)
        probability = torch.sigmoid(predictions).item()

    return probability


def main():
    while True:
        try:
            ans = int(input("exit: 9\ntrain and validation: 1\ntest my text: 2\n"))
            if ans == 9:
                break
            elif ans == 1:
                train_and_validation(3)
            elif ans == 2:
                text = input("input text you want to check:\n")
                probability = check_test(text=text)
                probability = int(probability * 100)
                print(f"{probability} %")
        except ValueError:
            print("incorrect input")
        except Exception as e:
            print(f"Error:\n{e}")
    
if __name__ == "__main__":
    main()






