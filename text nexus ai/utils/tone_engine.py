import logging
from typing import Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .chunking_utils import chunk_text, merge_paraphrased_chunks, should_chunk

logger = logging.getLogger(__name__)

class ToneEngine:
    """
    Multi-tone paraphrasing engine with instruction-style prompts.
    Forces the model to rewrite text instead of copying it.
    """
    
    # Prompt engineering for tone handling (as per requirements)
    TONE_PROMPTS = {
        'formal': 'paraphrase in a formal tone: {text}',
        'informal': 'paraphrase in a casual tone: {text}',
        'creative': 'paraphrase creatively: {text}',
        'default': 'paraphrase: {text}'
    }
    
    # Generation parameters as per requirements
    GENERATION_PARAMS = {
        'num_beams': 5,
        'temperature': 1.0,
        'max_length': 256,
        'repetition_penalty': 1.2,
        'early_stopping': True,
        'do_sample': True,
        'no_repeat_ngram_size': 2,
    }
    
    def __init__(self, model: AutoModelForSeq2SeqLM, tokenizer: AutoTokenizer, device: torch.device):
        """
        Initialize the tone engine with a T5 model.
        
        Args:
            model: Pre-loaded T5 model
            tokenizer: Pre-loaded T5 tokenizer
            device: torch device (cuda or cpu)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        logger.info(f"ToneEngine initialized with prompt engineering on device: {device}")
        
    def paraphrase_chunk(self, text: str, tone: str = 'creative') -> str:
        """
        Paraphrase a single chunk of text with specified tone using prompt engineering.
        
        Args:
            text: Input text to paraphrase
            tone: One of 'formal', 'informal', 'creative'
            
        Returns:
            Paraphrased text
        """
        if tone not in self.TONE_PROMPTS:
            logger.warning(f"Unknown tone '{tone}', using default prompt")
            tone = 'default'
        
        try:
            # Use prompt engineering for tone handling
            prompt_template = self.TONE_PROMPTS[tone]
            input_text = prompt_template.format(text=text)
            
            logger.debug(f"Using prompt for tone '{tone}': {input_text[:100]}...")
            
            # Tokenize with proper truncation for long text
            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=False
            )
            input_ids = inputs.input_ids.to(self.device)
            attention_mask = inputs.attention_mask.to(self.device)
            
            # Prepare generation parameters
            gen_params = self.GENERATION_PARAMS.copy()
            gen_params['pad_token_id'] = self.tokenizer.pad_token_id
            gen_params['eos_token_id'] = self.tokenizer.eos_token_id
            
            # Generate paraphrase with torch.no_grad() for CPU efficiency
            logger.debug(f"Generating with params: num_beams={gen_params['num_beams']}, temp={gen_params['temperature']}, rep_penalty={gen_params['repetition_penalty']}")
            
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **gen_params
                )
            
            # Decode output
            paraphrased = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            ).strip()
            
            # Validate output
            if not paraphrased or len(paraphrased) < 5:
                logger.warning(f"Generated text too short: '{paraphrased}', returning original")
                return text
            
            logger.info(f"Successfully generated {tone} paraphrase: {paraphrased[:80]}...")
            return paraphrased if paraphrased else text
            
        except Exception as e:
            logger.error(f"Error in paraphrase_chunk for tone '{tone}': {str(e)}", exc_info=True)
            return text
    
    def paraphrase_long_text(self, text: str, tone: str = 'creative') -> str:
        """
        Paraphrase long text (up to 1000 words) by chunking, processing, and merging.
        
        Args:
            text: Input text (can be very long, up to 1000 words)
            tone: One of 'formal', 'informal', 'creative'
            
        Returns:
            Paraphrased text
        """
        # For shorter texts, process directly
        if not should_chunk(text, threshold=300):
            return self.paraphrase_chunk(text, tone)
        
        logger.info(f"Text requires chunking for tone '{tone}' (length: {len(text)} chars)")
        chunks = chunk_text(text, max_tokens=250)
        logger.info(f"Split into {len(chunks)} chunks")
        
        paraphrased_chunks = []
        for i, chunk in enumerate(chunks):
            logger.info(f"Processing chunk {i+1}/{len(chunks)} ({len(chunk)} chars)")
            paraphrased = self.paraphrase_chunk(chunk, tone)
            paraphrased_chunks.append(paraphrased)
        
        # Merge chunks back together
        merged = merge_paraphrased_chunks(paraphrased_chunks)
        logger.info(f"Merged {len(chunks)} chunks into final text ({len(merged)} chars)")
        return merged
    
    def paraphrase_all_tones(self, text: str) -> Dict[str, str]:
        """
        Generate paraphrases for all three tones.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with keys 'formal', 'informal', 'creative'
        """
        results = {}
        
        for tone in ['formal', 'informal', 'creative']:
            try:
                logger.info(f"Generating {tone} paraphrase with prompt engineering")
                results[tone] = self.paraphrase_long_text(text, tone)
            except Exception as e:
                logger.error(f"Failed to generate {tone} paraphrase: {str(e)}")
                results[tone] = text
        
        return results

