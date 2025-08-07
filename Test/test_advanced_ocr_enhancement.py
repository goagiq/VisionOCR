#!/usr/bin/env python3
"""
Test script for Advanced OCR Enhancement System
Demonstrates machine learning methods, ensemble approaches, and benchmarking
"""

import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from advanced_ocr_enhancement import (
        AdvancedOCRSystem, 
        TraditionalOCRExtractor, 
        VisionModelExtractor, 
        EnsembleExtractor,
        BenchmarkSuite,
        MLQualityPredictor
    )
except ImportError as e:
    print(f"Error importing advanced OCR system: {e}")
    print("Make sure advanced_ocr_enhancement.py is in the src directory")
    sys.exit(1)

import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctname)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_single_extraction():
    """Test single image extraction with different methods"""
    print("\n" + "="*60)
    print("TESTING SINGLE IMAGE EXTRACTION")
    print("="*60)
    
    # Test image
    test_image = Path("Receipts/walmart.png")
    if not test_image.exists():
        print(f"Test image {test_image} not found")
        return
    
    # Initialize system
    system = AdvancedOCRSystem()
    
    print(f"Testing extraction on: {test_image}")
    print(f"Available extractors: {[e.get_name() for e in system.extractors]}")
    
    # Test each extractor individually
    for extractor in system.extractors:
        print(f"\n--- Testing {extractor.get_name()} ---")
        try:
            start_time = time.time()
            result = extractor.extract(test_image)
            processing_time = time.time() - start_time
            
            print(f"Method: {result.method}")
            print(f"Confidence: {result.confidence:.3f}")
            print(f"Quality Score: {result.quality_score:.3f}")
            print(f"Processing Time: {result.processing_time:.2f}s")
            print(f"Text Length: {len(result.text)} characters")
            print(f"First 200 chars: {result.text[:200]}...")
            
        except Exception as e:
            print(f"Error with {extractor.get_name()}: {e}")
    
    # Test ensemble approach
    print(f"\n--- Testing Ensemble Approach ---")
    try:
        result = system.extract_text(test_image, use_ml_enhancement=False)
        print(f"Best Method: {result.method}")
        print(f"Confidence: {result.confidence:.3f}")
        print(f"Quality Score: {result.quality_score:.3f}")
        print(f"Processing Time: {result.processing_time:.2f}s")
        print(f"Text Length: {len(result.text)} characters")
        print(f"First 200 chars: {result.text[:200]}...")
        
    except Exception as e:
        print(f"Ensemble extraction failed: {e}")


def test_benchmarking():
    """Test benchmarking functionality"""
    print("\n" + "="*60)
    print("TESTING BENCHMARKING SUITE")
    print("="*60)
    
    # Get test images
    test_images = []
    receipts_dir = Path("Receipts")
    if receipts_dir.exists():
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            test_images.extend(receipts_dir.glob(ext))
    
    if not test_images:
        print("No test images found in Receipts directory")
        return
    
    print(f"Found {len(test_images)} test images")
    
    # Initialize benchmark suite
    benchmark_suite = BenchmarkSuite()
    
    # Create extractors for benchmarking
    extractors = []
    
    # Traditional OCR
    try:
        extractors.append(TraditionalOCRExtractor())
        print("✓ Traditional OCR extractor added")
    except Exception as e:
        print(f"✗ Traditional OCR extractor failed: {e}")
    
    # Vision models
    vision_models = ["llava:7b", "granite3.2-vision:latest"]
    for model in vision_models:
        try:
            extractors.append(VisionModelExtractor(model))
            print(f"✓ Vision model {model} added")
        except Exception as e:
            print(f"✗ Vision model {model} failed: {e}")
    
    if len(extractors) < 2:
        print("Need at least 2 extractors for meaningful benchmarking")
        return
    
    # Run benchmark
    print(f"\nRunning benchmark with {len(extractors)} extractors on {len(test_images)} images...")
    results = benchmark_suite.run_benchmark(extractors, test_images)
    
    # Display results
    if results and 'results' in results:
        print("\nBENCHMARK RESULTS:")
        print("-" * 40)
        
        for extractor_name, extractor_results in results['results'].items():
            metrics = extractor_results['aggregate_metrics']
            print(f"\n{extractor_name}:")
            print(f"  Avg Confidence: {metrics['avg_confidence']:.3f}")
            print(f"  Avg Quality Score: {metrics['avg_quality_score']:.3f}")
            print(f"  Avg Processing Time: {metrics['avg_processing_time']:.2f}s")
            print(f"  Avg Memory Usage: {metrics['avg_memory_usage']:.1f}MB")
            print(f"  Success Rate: {metrics['success_rate']:.1%}")
        
        # Show rankings
        if 'rankings' in results:
            print("\nRANKINGS:")
            print("-" * 20)
            for metric, ranking in results['rankings'].items():
                print(f"{metric}: {ranking[0]} (best)")


def test_ml_quality_predictor():
    """Test ML quality predictor functionality"""
    print("\n" + "="*60)
    print("TESTING ML QUALITY PREDICTOR")
    print("="*60)
    
    # Initialize predictor
    predictor = MLQualityPredictor()
    
    # Test with sample data (in real scenario, this would be labeled training data)
    print("ML Quality Predictor initialized")
    print("Note: Training requires labeled data with ground truth quality scores")
    print("For demonstration, using default quality scoring")
    
    # Test feature extraction
    test_image = Path("Receipts/walmart.png")
    if test_image.exists():
        try:
            # Create a sample extraction result
            from advanced_ocr_enhancement import ExtractionResult
            sample_result = ExtractionResult(
                text="WALMART\nBREAD $2.88\nTOTAL $12.34",
                confidence=0.8,
                method="Test",
                processing_time=1.0,
                quality_score=0.7,
                metadata={}
            )
            
            # Extract features
            features = predictor.extract_features(test_image, sample_result)
            print(f"Feature vector shape: {features.shape}")
            print(f"Features extracted successfully")
            
        except Exception as e:
            print(f"Feature extraction failed: {e}")


def test_performance_comparison():
    """Compare performance across different approaches"""
    print("\n" + "="*60)
    print("PERFORMANCE COMPARISON")
    print("="*60)
    
    test_image = Path("Receipts/walmart.png")
    if not test_image.exists():
        print(f"Test image {test_image} not found")
        return
    
    # Test different approaches
    approaches = [
        ("Traditional OCR", TraditionalOCRExtractor()),
        ("Vision Model (LLaVA)", VisionModelExtractor("llava:7b")),
    ]
    
    results = []
    
    for name, extractor in approaches:
        print(f"\nTesting {name}...")
        try:
            start_time = time.time()
            result = extractor.extract(test_image)
            processing_time = time.time() - start_time
            
            results.append({
                'name': name,
                'processing_time': processing_time,
                'confidence': result.confidence,
                'quality_score': result.quality_score,
                'text_length': len(result.text),
                'success': True
            })
            
            print(f"  Processing Time: {processing_time:.2f}s")
            print(f"  Confidence: {result.confidence:.3f}")
            print(f"  Quality Score: {result.quality_score:.3f}")
            print(f"  Text Length: {len(result.text)} chars")
            
        except Exception as e:
            print(f"  Failed: {e}")
            results.append({
                'name': name,
                'processing_time': 0,
                'confidence': 0,
                'quality_score': 0,
                'text_length': 0,
                'success': False
            })
    
    # Display comparison
    print("\nPERFORMANCE COMPARISON SUMMARY:")
    print("-" * 50)
    print(f"{'Method':<25} {'Time(s)':<8} {'Conf':<6} {'Quality':<8} {'Length':<8}")
    print("-" * 50)
    
    for result in results:
        if result['success']:
            print(f"{result['name']:<25} {result['processing_time']:<8.2f} "
                  f"{result['confidence']:<6.3f} {result['quality_score']:<8.3f} "
                  f"{result['text_length']:<8}")
        else:
            print(f"{result['name']:<25} {'FAILED':<8}")


def test_ensemble_effectiveness():
    """Test ensemble approach effectiveness"""
    print("\n" + "="*60)
    print("ENSEMBLE EFFECTIVENESS TEST")
    print("="*60)
    
    test_image = Path("Receipts/walmart.png")
    if not test_image.exists():
        print(f"Test image {test_image} not found")
        return
    
    # Create individual extractors
    extractors = []
    try:
        extractors.append(TraditionalOCRExtractor())
        extractors.append(VisionModelExtractor("llava:7b"))
    except Exception as e:
        print(f"Failed to create extractors: {e}")
        return
    
    if len(extractors) < 2:
        print("Need at least 2 extractors for ensemble")
        return
    
    # Test individual extractors
    individual_results = []
    for extractor in extractors:
        try:
            result = extractor.extract(test_image)
            individual_results.append(result)
            print(f"{extractor.get_name()}: Quality={result.quality_score:.3f}, "
                  f"Confidence={result.confidence:.3f}")
        except Exception as e:
            print(f"{extractor.get_name()}: Failed - {e}")
    
    # Test ensemble
    try:
        ensemble = EnsembleExtractor(extractors)
        ensemble_result = ensemble.extract(test_image)
        
        print(f"\nEnsemble Result:")
        print(f"  Quality Score: {ensemble_result.quality_score:.3f}")
        print(f"  Confidence: {ensemble_result.confidence:.3f}")
        print(f"  Processing Time: {ensemble_result.processing_time:.2f}s")
        
        # Compare with best individual
        best_individual = max(individual_results, key=lambda r: r.quality_score * r.confidence)
        improvement = (ensemble_result.quality_score * ensemble_result.confidence) - \
                     (best_individual.quality_score * best_individual.confidence)
        
        print(f"\nImprovement over best individual: {improvement:.3f}")
        
    except Exception as e:
        print(f"Ensemble failed: {e}")


def main():
    """Main test function"""
    print("ADVANCED OCR ENHANCEMENT SYSTEM - TEST SUITE")
    print("=" * 60)
    
    # Check dependencies
    print("Checking dependencies...")
    try:
        import numpy as np
        print("✓ NumPy available")
    except ImportError:
        print("✗ NumPy not available - install with: pip install numpy")
    
    try:
        import cv2
        print("✓ OpenCV available")
    except ImportError:
        print("✗ OpenCV not available - install with: pip install opencv-python")
    
    try:
        import sklearn
        print("✓ Scikit-learn available")
    except ImportError:
        print("✗ Scikit-learn not available - install with: pip install scikit-learn")
    
    try:
        import ollama
        print("✓ Ollama available")
    except ImportError:
        print("✗ Ollama not available - install with: pip install ollama")
    
    print()
    
    # Run tests
    try:
        test_single_extraction()
        test_performance_comparison()
        test_ensemble_effectiveness()
        test_ml_quality_predictor()
        test_benchmarking()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\nTests interrupted by user")
    except Exception as e:
        print(f"\nTest suite failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
