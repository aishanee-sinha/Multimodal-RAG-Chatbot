"""
Batch Processing Script
Processes multiple questions from a CSV file
"""
import time
import csv
import pandas as pd
from retriever import Retriever, serialize_top_docs
from answer_generator import AnswerGenerator


def process_questions_batch(
    input_csv: str = "questions.csv",
    output_csv: str = "answers.csv",
    rate_limit_seconds: int = 20
):
    """
    Process questions from CSV file in batch.
    
    Args:
        input_csv: Path to input CSV with questions
        output_csv: Path to output CSV for answers
        rate_limit_seconds: Seconds to wait between questions
    """
    # Read input CSV
    df = pd.read_csv(input_csv, sep=None, engine="python")
    
    # Initialize components
    retriever = Retriever()
    generator = AnswerGenerator()
    
    results = []
    conv_hist = {}  # Conversation history per conversation_id
    
    try:
        for ii, row in df.iterrows():
            cid = row["conversation_id"]
            qid = row["id"]
            qnum = row["question_id"]
            question = row["question"]
            
            print(f"\n{'='*60}")
            print(f"Processing [{ii+1}/{len(df)}]")
            print(f"Conversation: {cid} | Question ID: {qid}")
            print(f"Question: {question}")
            print('='*60)
            
            # Get conversation history
            history = conv_hist.get(cid, [])
            
            # Retrieve context
            print("Retrieving context...")
            result_text, images = retriever.retrieve_context(
                question, 
                history, 
                img_threshold=0.0
            )
            
            # Serialize documents
            serialized_text = serialize_top_docs(result_text)
            
            # Generate answer
            print("Generating answer...")
            answer, fig_refs = generator.generate_answer(
                question, 
                serialized_text, 
                images
            )
            
            # Format figure references
            if not fig_refs:
                fig_refs = "0"
            else:
                fig_refs = f"Figure {fig_refs}"
            
            print(f"\nAnswer: {answer}")
            print(f"Figure Reference: {fig_refs}")
            
            # Store result
            results.append({
                "id": qid,
                "conversation_id": cid,
                "question_id": qnum,
                "answer": answer,
                "figure_references": fig_refs
            })
            
            # Update conversation history
            conv_hist.setdefault(cid, []).append(question)
            
            # Rate limiting
            if ii < len(df) - 1:
                print(f"\nWaiting {rate_limit_seconds}s for next question...")
                time.sleep(rate_limit_seconds)
    
    except Exception as e:
        print(f"\nException occurred: {e}")
    
    finally:
        # Write results to CSV
        print(f"\n{'='*60}")
        print(f"Writing results to {output_csv}...")
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "id", 
                "conversation_id", 
                "question_id", 
                "answer", 
                "figure_references"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"Completed! Wrote {len(results)} answers to {output_csv}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Batch process questions from CSV"
    )
    parser.add_argument(
        '--input',
        type=str,
        default='questions.csv',
        help='Input CSV file with questions'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='answers.csv',
        help='Output CSV file for answers'
    )
    parser.add_argument(
        '--rate-limit',
        type=int,
        default=20,
        help='Seconds to wait between questions'
    )
    
    args = parser.parse_args()
    
    process_questions_batch(
        input_csv=args.input,
        output_csv=args.output,
        rate_limit_seconds=args.rate_limit
    )
