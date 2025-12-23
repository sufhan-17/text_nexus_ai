import re
from typing import List, Tuple

# Optional nltk import
try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        try:
            nltk.download('punkt', quiet=True)
        except Exception:
            pass
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using NLTK if available, otherwise regex."""
    if NLTK_AVAILABLE:
        try:
            sentences = nltk.sent_tokenize(text)
            return sentences
        except Exception:
            pass
    
    # Fallback to regex-based sentence splitting
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

def chunk_text(text: str, max_tokens: int = 400) -> List[str]:
    """
    Split text into chunks that preserve sentence boundaries.
    Each chunk will be at most max_tokens tokens.
    """
    sentences = split_into_sentences(text)
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_tokens = len(sentence.split())
        
        if current_length + sentence_tokens > max_tokens and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_tokens
        else:
            current_chunk.append(sentence)
            current_length += sentence_tokens
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def merge_paraphrased_chunks(chunks: List[str]) -> str:
    """
    Merge paraphrased chunks back together intelligently.
    Ensures proper spacing and capitalization.
    """
    if not chunks:
        return ""
    
    merged = []
    
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
            
        if i == 0:
            merged.append(chunk)
        else:
            if chunk[0].islower() and merged[-1][-1] not in '.!?':
                merged.append(chunk)
            else:
                merged.append(chunk)
    
    result = ' '.join(merged)
    result = re.sub(r'\s+([,.;:!?])', r'\1', result)
    result = re.sub(r'\s+', ' ', result)
    
    return result.strip()

def estimate_token_count(text: str) -> int:
    """Estimate token count (simple word-based approximation)."""
    return len(text.split())

def should_chunk(text: str, threshold: int = 400) -> bool:
    """Determine if text should be chunked based on token count."""
    return estimate_token_count(text) > threshold
