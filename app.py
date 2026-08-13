#!/usr/bin/env python3
"""
Hand Gesture Recognition - Main Application
A 10/10 professional hand gesture recognition system using MediaPipe and Machine Learning
"""

import os
import sys
import argparse
from inference import GestureInference
from train import main as train_model
from config import MODEL_PATH, DATA_PATH

def check_setup():
    """
    Check if the project is properly set up
    """
    print("=" * 60)
    print("🤚 Hand Gesture Recognition System")
    print("=" * 60)
    
    # Check for data
    if not os.path.exists(DATA_PATH):
        print(f"⚠️  No data file found at: {DATA_PATH}")
        print("   Please collect data first using collect_data.py")
        print("   Or train with: python train.py")
    else:
        print(f"✅ Data file found: {DATA_PATH}")
    
    # Check for model
    if os.path.exists(MODEL_PATH):
        print(f"✅ Model found: {MODEL_PATH}")
    else:
        print(f"⚠️  No model found at: {MODEL_PATH}")
        print("   Please train the model first: python train.py")
    
    print("=" * 60)

def main():
    """
    Main entry point
    """
    parser = argparse.ArgumentParser(description="Hand Gesture Recognition System")
    parser.add_argument('--mode', type=str, default='inference', 
                       choices=['inference', 'train', 'check'],
                       help='Mode to run: inference, train, or check')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index to use (default: 0)')
    
    args = parser.parse_args()
    
    if args.mode == 'check':
        check_setup()
        return
    
    if args.mode == 'train':
        print("Starting training mode...")
        train_model()
        return
    
    if args.mode == 'inference':
        print("Starting inference mode...")
        inference = GestureInference()
        inference.run()
        return

if __name__ == "__main__":
    main()