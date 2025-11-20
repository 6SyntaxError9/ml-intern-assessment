from collections import defaultdict, Counter
import random
import math
import numpy as np

class TrigramModel:
    """
    A Trigram Language Model implementation that learns from text corpus
    and can generate text & calculate probabilities.
    """
    
    def __init__(self, corpus_path=None):
        """
        Initialize the trigram model.
        
        Args:
            corpus_path: Path to the training corpus file
        """
        self.unigramcounts = defaultdict(int)
        self.bigramcounts = defaultdict(int)
        self.trigramcounts = defaultdict(int)
        
        self.unigrams = Counter()
        self.bigrams = Counter()
        self.trigrams = Counter()
        
        self.vocabulary = set()
        self.total_words = 0
        
        if corpus_path:
            self.train(corpus_path)
    
    def tokenize(self, text):
        """
        Tokenize text into words (basic tokenization).
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        # Basic tokenization - split on whitespace and convert to lowercase
        tokens = text.lower().split()
        return tokens
    
    def train(self, corpus_path):
        """
        Train the model on a corpus file.
        
        Args:
            corpus_path: Path to the training corpus
        """
        with open(corpus_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Tokenize the entire corpus
        tokens = self.tokenize(text)
        self.total_words = len(tokens)
        
        # Add START and END tokens for sentence boundaries
        tokens = ['<START>', '<START>'] + tokens + ['<END>']
        
        # Build vocabulary
        self.vocabulary = set(tokens)
        
        # Count n-grams
        for i in range(len(tokens)):
            # Unigrams
            if i < len(tokens):
                unigram = (tokens[i],)
                self.unigramcounts[unigram] += 1
                self.unigrams[tokens[i]] += 1
            
            # Bigrams
            if i < len(tokens) - 1:
                bigram = (tokens[i], tokens[i+1])
                self.bigramcounts[bigram] += 1
                self.bigrams[bigram] += 1
            
            # Trigrams
            if i < len(tokens) - 2:
                trigram = (tokens[i], tokens[i+1], tokens[i+2])
                self.trigramcounts[trigram] += 1
                self.trigrams[trigram] += 1
    
    def get_probability(self, w1, w2, w3, smoothing=0.1):
        """
        Calculate the probability of word w3 given w1 and w2 using smoothing.
        P(w3 | w1, w2) with add-k smoothing
        
        Args:
            w1: First context word
            w2: Second context word
            w3: Target word
            smoothing: Smoothing parameter (default 0.1)
            
        Returns:
            Probability value
        """
        trigram = (w1, w2, w3)
        bigram = (w1, w2)
        
        trigram_count = self.trigramcounts.get(trigram, 0)
        bigram_count = self.bigramcounts.get(bigram, 0)
        
        vocab_size = len(self.vocabulary)
        
        # Add-k smoothing
        probability = (trigram_count + smoothing) / (bigram_count + smoothing * vocab_size)
        
        return probability
    
    def get_probability_sequence(self, sequence, smoothing=0.1):
        """
        Calculate the probability of a sequence of words.
        
        Args:
            sequence: List of words
            smoothing: Smoothing parameter
            
        Returns:
            Log probability of the sequence
        """
        tokens = ['<START>', '<START>'] + self.tokenize(' '.join(sequence)) + ['<END>']
        log_prob = 0.0
        
        for i in range(2, len(tokens)):
            prob = self.get_probability(tokens[i-2], tokens[i-1], tokens[i], smoothing)
            if prob > 0:
                log_prob += math.log(prob)
            else:
                log_prob += math.log(1e-10)  # Avoid log(0)
        
        return log_prob
    
    def generate_text(self, length=20, start_words=None):
        """
        Generate text using the trigram model.
        
        Args:
            length: Number of words to generate
            start_words: Optional starting words (list of 2 words)
            
        Returns:
            Generated text string
        """
        if start_words is None:
            current = ['<START>', '<START>']
        else:
            current = list(start_words[-2:])
        
        generated = []
        
        for _ in range(length):
            # Find all possible next words given current context
            possible_trigrams = []
            probabilities = []
            
            for trigram, count in self.trigramcounts.items():
                if trigram[0] == current[-2] and trigram[1] == current[-1]:
                    possible_trigrams.append(trigram[2])
                    probabilities.append(count)
            
            if not possible_trigrams:
                # Fallback to bigram or random word
                for bigram, count in self.bigramcounts.items():
                    if bigram[0] == current[-1]:
                        possible_trigrams.append(bigram[1])
                        probabilities.append(count)
            
            if not possible_trigrams:
                break
            
            # Normalize probabilities
            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]
            
            # Sample next word
            next_word = random.choices(possible_trigrams, weights=probabilities)[0]
            
            if next_word == '<END>':
                break
            
            generated.append(next_word)
            current.append(next_word)
            current.pop(0)
        
        return ' '.join(generated)
    
    
        with open(test_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        tokens = self.tokenize(text)
        tokens = ['<START>', '<START>'] + tokens + ['<END>']
        
        log_prob_sum = 0.0
        word_count = 0
        
        for i in range(2, len(tokens)):
            prob = self.get_probability(tokens[i-2], tokens[i-1], tokens[i], smoothing)
            if prob > 0:
                log_prob_sum += math.log(prob)
            else:
                log_prob_sum += math.log(1e-10)
            word_count += 1
        
        
    
    def __str__(self):
        """String representation of the model."""
        return f"TrigramModel(vocab_size={len(self.vocabulary)}, total_words={self.total_words})"
