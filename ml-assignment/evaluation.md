# Design Choices and Implementation Details

## Architecture Overview
The TrigramModel class implements a statistical language model using trigram probabilities with add-k smoothing.

## Key Design Decisions

### 1. Data Structures
- **Dictionaries**: Used `defaultdict` for n-gram counts to handle missing keys gracefully
- **Counter**: Employed for frequency counting (alternative storage)
- **Set**: Maintained vocabulary as a set for O(1) lookup time

### 2. Smoothing Strategy
- Implemented **Add-k smoothing** with default k=0.1
- Prevents zero probabilities for unseen trigrams
- Formula: `P(w3|w1,w2) = (count(w1,w2,w3) + k) / (count(w1,w2) + k*V)`
- Smoothing parameter is configurable for tuning

### 3. Tokenization
- Simple whitespace-based tokenization with lowercase normalization
- Can be extended to handle punctuation and special characters
- Added `<START>` and `<END>` tokens for sentence boundaries

### 4. Text Generation
- Uses weighted random sampling based on trigram frequencies
- Graceful fallback to bigrams when trigrams are unavailable
- Stops at `<END>` token or specified length


## Performance Considerations
- Time Complexity: O(n) for training where n is corpus size
- Space Complexity: O(v³) worst case for trigrams where v is vocabulary size
- Used defaultdict to optimize memory for sparse n-gram distributions

## Testing Steps

### 1. Clone and Setup
git clone https://github.com/YOUR_USERNAME/ml-intern-assessment.git
cd ml-intern-assessment
pip install -r requirements.txt

text

### 2. Run Unit Tests
pytest trigram-assignment/tests/test_ngram.py -v

text

### 3. Manual Testing
from src.ngram_model import TrigramModel

Test with sample corpus
model = TrigramModel()
model.train('path/to/corpus.txt')

Test text generation
print(model.generate_text(20))

Test probability calculation
print(model.get_probability('the', 'quick', 'brown'))



## Potential Improvements
1. **Advanced Smoothing**: Implement Kneser-Ney or Good-Turing smoothing
2. **Backoff Strategy**: Better handling of unseen contexts
3. **Tokenization**: Use NLTK or spaCy for robust tokenization
4. **Caching**: Memoize frequently accessed probabilities
5. **Parallel Processing**: Speed up training with multiprocessing

## Time Complexity Analysis
- Training: O(n) where n = number of tokens
- Probability lookup: O(1) with hash tables
- Text generation: O(k*m) where k = length, m = avg trigrams per context