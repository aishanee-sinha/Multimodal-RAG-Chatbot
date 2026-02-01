"""
Answer Generation Module
Generates answers using retrieved context and LLM
"""
import os
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image
from google import genai
from google.genai import types
from config import LLM_MODEL_NAME


ANSWER_PROMPT = """
Retrieved evidence:
{retrieved_block}

User question:
{question}
"""

SYSTEM_INSTRUCTION = """
You are an evidence-based assistant. Use ONLY the retrieved evidence and the image provided to \
answer the user's question. Only provide factual answers.

GUIDELINES:
1) Produce a concise direct answer (1-3 sentences).
   Maintain conversation context across multiple turns
2) Reference previous messages when relevant.
3) Give more importance to texts that have high scores.
4) Provide natural, engaging responses (not robotic)
5) Appropriately cite figures/tables (e.g., "As shown in Figure 5...")
6) Do NOT hallucinate facts not present in the retrieved texts.
"""


class AnswerGenerator:
    """Generates answers using retrieved context"""
    
    def __init__(self):
        """Initialize Gemini client"""
        self.client = genai.Client()
    
    def generate_answer(
        self, 
        question: str, 
        doc_texts: str, 
        artifacts: List[Dict], 
        image_dir: str = "./figures_method1"
    ) -> Tuple[str, Optional[str]]:
        """
        Generate answer from retrieved context.
        
        Args:
            question: User's question
            doc_texts: Serialized document texts
            artifacts: List of image artifacts
            image_dir: Directory containing image files
        
        Returns:
            tuple: (answer text, figure reference or None)
        """
        retrieved_block = doc_texts
        
        top_image = None
        image_content = None
        
        if len(artifacts) > 0:
            top_image = artifacts[0]
            image_filename = top_image['fields'].get('filename', '')
            
            if image_filename.endswith('.png'):
                image_path = os.path.join(image_dir, image_filename)
                if os.path.exists(image_path):
                    image_content = Image.open(image_path)
        
        # Create prompt
        prompt = ANSWER_PROMPT.format(
            retrieved_block=retrieved_block, 
            question=question
        )
        
        # Prepare contents
        contents = [prompt]
        if image_content:
            contents.insert(0, image_content)
        
        # Generate response
        response = self.client.models.generate_content(
            model=LLM_MODEL_NAME,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION
            ),
            contents=contents
        )
        
        answer = response.text.strip()
        figure_ref = top_image['_id'] if top_image else None
        
        return answer, figure_ref
