#!/usr/bin/env python3
"""
Test script to verify vision model integration with ollama.chat()
for models that don't support tools.
"""

import sys
import os
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from receipt_ocr_scanner import OptimizedReceiptOCRScanner
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_vision_model_integration():
    """Test the vision model integration with different models"""
    
    # Test models
    test_models = ['llava:7b', 'llava:13b', 'llava:latest']
    
    # Find a test image
    test_image_path = Path("Receipts/walmart.png")
    if not test_image_path.exists():
        logger.error(f"Test image not found: {test_image_path}")
        return False
    
    logger.info("Testing vision model integration...")
    
    for model in test_models:
        logger.info(f"\n{'='*50}")
        logger.info(f"Testing model: {model}")
        logger.info(f"{'='*50}")
        
        try:
            # Initialize scanner with the model
            scanner = OptimizedReceiptOCRScanner(
                model=model,
                use_hybrid_ocr=False,  # Skip traditional OCR for testing
                max_image_size=600,  # Smaller for faster testing
                compression_quality=80
            )
            
            # Test model compatibility
            logger.info("Testing model compatibility...")
            is_vision = scanner._is_vision_model()
            is_compatible = scanner._test_model_compatibility()
            
            logger.info(f"Vision model: {is_vision}")
            logger.info(f"Compatible: {is_compatible}")
            
            if not is_compatible:
                logger.warning(f"Model {model} is not compatible")
                continue
            
            # Test extraction
            logger.info("Testing receipt extraction...")
            result = scanner.extract_receipt_data(test_image_path)
            
            if "error" in result:
                logger.error(f"Extraction failed: {result['error']}")
            else:
                logger.info("Extraction successful!")
                logger.info(f"Processing time: {result.get('processing_time', 0):.2f}s")
                logger.info(f"Method: {result.get('extraction_method', 'unknown')}")
                
                # Show some extracted data
                parsed_data = result.get('parsed_data', {})
                if parsed_data:
                    logger.info("Extracted data:")
                    for key, value in list(parsed_data.items())[:5]:  # Show first 5 items
                        if value and str(value).strip():
                            logger.info(f"  {key}: {value}")
            
        except Exception as e:
            logger.error(f"Error testing model {model}: {e}")
            continue
    
    logger.info("\nVision model integration test completed!")
    return True

def test_fallback_mechanism():
    """Test the fallback mechanism for incompatible models"""
    
    logger.info("\nTesting fallback mechanism...")
    
    # Test with a potentially incompatible model
    test_model = "llama2:7b"  # This model typically doesn't support vision
    
    try:
        scanner = OptimizedReceiptOCRScanner(model=test_model)
        
        # Check if fallback is suggested
        fallback = scanner._get_fallback_model()
        logger.info(f"Original model: {test_model}")
        logger.info(f"Fallback model: {fallback}")
        
        if fallback != test_model:
            logger.info("Fallback mechanism working correctly")
        else:
            logger.warning("No fallback available")
            
    except Exception as e:
        logger.error(f"Error testing fallback: {e}")
    
    return True

if __name__ == "__main__":
    print("Testing Vision Model Integration with ollama.chat()")
    print("=" * 60)
    
    try:
        # Test basic integration
        test_vision_model_integration()
        
        # Test fallback mechanism
        test_fallback_mechanism()
        
        print("\n✅ All tests completed!")
        
    except KeyboardInterrupt:
        print("\n❌ Testing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Testing failed: {e}")
        sys.exit(1)
