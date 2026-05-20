import pandas as pd
import numpy as np
import pickle
import re
from tqdm import tqdm    
    
    
    
def tf_idf_fit(self):
        with open('../BPE/Data/text.txt', 'r') as file:
            text = file.read()
            result = re.split(r'[\n]', text)
            self.cleaned_texts = []
            for text in tqdm(result):
                tokens = [str(self.cehrbert_Converter.vocab[int(x)]) for x in text.replace("#", " ").split() if int(x) in self.cehrbert_Converter.vocab.index]
                if tokens:
                    self.cleaned_texts.append(tokens)

            self.cleaned_texts  = [" ".join(tokens) for tokens in self.cleaned_texts]
            self.tfidf_matrix = self.vectorizer.fit_transform(self.cleaned_texts)
            self.feature_names = self.vectorizer.get_feature_names_out()
            with open("./data/vectorizer.pkl", "wb") as f:
                pickle.dump(self.vectorizer, f)

def tf_idf_matrix_load(self):
    with open("./data/vectorizer.pkl", "rb") as f:
        self.vectorizer = pickle.load(f)
    self.feature_names = self.vectorizer.get_feature_names_out()
    #self.tfidf_matrix = sparse.load_npz("./data/tfidf_matrix.npz")
    #self.feature_names = np.load("./data/feature_names.npy", allow_pickle=True)

def tf_idf_extract_keywords(self, new_document, top_n=5, extract_option = 'top_n'):
    new_tfidf = self.vectorizer.transform([new_document]) 
    tfidf_scores = new_tfidf.toarray().flatten()
    if extract_option == 'top_n':
        sampled_indices = tfidf_scores.argsort()[-top_n:][::-1]

    elif extract_option == 'poisson':
        threshold = 0.01
        filtered_indices = np.where(tfidf_scores > threshold)[0]
        filtered_scores = tfidf_scores[filtered_indices]
        probabilities = filtered_scores / filtered_scores.sum()
        max_samples = len(filtered_indices)
        doc_length = len(set(new_document.split()))
        lam = doc_length / 10
        random_n = np.random.poisson(lam=lam)
        random_n = max(1, min(random_n, max_samples)) 
        if len(filtered_indices) == 0 :
            sampled_indices = []
        else:
            sampled_indices = np.random.choice(filtered_indices, size=random_n, replace=False, p=probabilities)
    top_keywords = [self.feature_names[i] for i in sampled_indices]
    return top_keywords
