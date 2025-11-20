# Trigram Language Model Implementation

## Overview
This project implements a Trigram Language Model that learns statistical patterns from text and can:
- Calculate n-gram probabilities with smoothing
- Generate text based on learned patterns

## Installation

pip install -r requirements.txt


## Running the Code

### Run Tests
pytest trigram-assignment/tests/test_ngram.py -v                   
//file name can be ml-assignment


### Use the Model
from src.ngram_model import TrigramModel

Train the model
model = TrigramModel('path/to/corpus.txt')

Generate text
text = model.generate_text(length=20)
print(text)

Calculate probability
prob = model.get_probability('the', 'quick', 'brown')


## Features
- **N-gram Counting**: Efficiently counts unigrams, bigrams, and trigrams
- **Add-k Smoothing**: Handles unseen n-grams gracefully
- **Text Generation**: Produces coherent text based on learned patterns

## Design Choices
See `evaluation.md` for detailed design decisions.