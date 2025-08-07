#!/usr/bin/env python3
"""
Test script for Receipt OCR Scanner
Tests various scenarios and model configurations
"""

import sys
import json
import time
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from receipt_ocr_scanner import ReceiptOCRScanner


def test_single_file_processing():
    """Test processing a single receipt file"""
    print("="*60)
    print("TESTING SINGLE FILE PROCESSING")
    print("="*60)
    
    # Initialize scanner
    scanner = ReceiptOCRScanner(
        input_dir="Receipts",
        output_dir="Test/test_results",
        model="llama3.2-vision:latest"
    )
    
    # Find a test file
    test_files = scanner.get_supported_files()
    if not test_files:
        print("No test files found in Receipts directory")
        return False
    
    test_file = test_files[0]
    print(f"Testing with file: {test_file.name}")
    
    # Process the file
    start_time = time.time()
    result = scanner.process_single_file(test_file)
    processing_time = time.time() - start_time
    
    print(f"Processing completed in {processing_time:.2f}s")
    print(f"Result: {result}")
    
    return result.get("success", False)


def test_bulk_scanning():
    """Test bulk scanning functionality"""
    print("\n" + "="*60)
    print("TESTING BULK SCANNING")
    print("="*60)
    
    # Initialize scanner
    scanner = ReceiptOCRScanner(
        input_dir="Receipts",
        output_dir="Test/test_results",
        model="llama3.2-vision:latest"
    )
    
    # Run bulk scan
    start_time = time.time()
    results = scanner.run_bulk_scan()
    total_time = time.time() - start_time
    
    print(f"Bulk scan completed in {total_time:.2f}s")
    
    if "scan_summary" in results:
        summary = results["scan_summary"]
        print(f"Summary: {summary['successful_files']}/{summary['total_files']} "
          f"files processed successfully")
        return summary['successful_files'] > 0
    else:
        print("Bulk scan failed")
        return False


def test_different_models():
    """Test with different vision models"""
    print("\n" + "="*60)
    print("TESTING DIFFERENT MODELS")
    print("="*60)
    
    models_to_test = [
        "llama3.2-vision:latest",
        "llava:latest",
        "minicpm-v:latest"
    ]
    
    results = {}
    
    for model in models_to_test:
        print(f"\nTesting model: {model}")
        
        try:
            scanner = ReceiptOCRScanner(
                input_dir="Receipts",
                output_dir=f"Test/test_results/{model.replace(':', '_')}",
                model=model
            )
            
            # Test with a single file
            test_files = scanner.get_supported_files()
            if test_files:
                test_file = test_files[0]
                start_time = time.time()
                result = scanner.process_single_file(test_file)
                processing_time = time.time() - start_time
                
                results[model] = {
                    "success": result.get("success", False),
                    "processing_time": processing_time,
                    "result": result
                }
                
                print(f"  Success: {result.get('success', False)}")
                print(f"  Time: {processing_time:.2f}s")
            else:
                print("  No test files found")
                results[model] = {"success": False, "error": "No test files"}
                
        except Exception as e:
            print(f"  Error: {e}")
            results[model] = {"success": False, "error": str(e)}
    
    return results


def test_image_processing():
    """Test image processing functionality"""
    print("\n" + "="*60)
    print("TESTING IMAGE PROCESSING")
    print("="*60)
    
    scanner = ReceiptOCRScanner()
    
    # Test with a sample file
    test_files = scanner.get_supported_files()
    if not test_files:
        print("No test files found")
        return False
    
    test_file = test_files[0]
    print(f"Testing image processing with: {test_file.name}")
    
    try:
        # Test base64 conversion
        base64_data = scanner._image_to_base64(test_file)
        print(f"Base64 conversion successful: {len(base64_data)} characters")
        
        # Test template loading
        template = scanner._load_template()
        print(f"Template loaded: {len(template)} fields")
        
        return True
        
    except Exception as e:
        print(f"Image processing test failed: {e}")
        return False


def test_error_handling():
    """Test error handling scenarios"""
    print("\n" + "="*60)
    print("TESTING ERROR HANDLING")
    print("="*60)
    
    # Test with non-existent directory
    try:
        scanner = ReceiptOCRScanner(input_dir="non_existent_dir")
        files = scanner.get_supported_files()
        print(f"Non-existent directory handled correctly: {len(files)} files found")
    except Exception as e:
        print(f"Error handling non-existent directory: {e}")
    
    # Test with non-existent file
    try:
        scanner = ReceiptOCRScanner()
        result = scanner.process_single_file(Path("non_existent_file.jpg"))
        print(f"Non-existent file handled: {result}")
    except Exception as e:
        print(f"Error handling non-existent file: {e}")
    
    return True


def main():
    """Run all tests"""
    print("RECEIPT OCR SCANNER TEST SUITE")
    print("="*60)
    
    # Create test results directory
    test_results_dir = Path("Test/test_results")
    test_results_dir.mkdir(parents=True, exist_ok=True)
    
    test_results = {
        "single_file": test_single_file_processing(),
        "bulk_scan": test_bulk_scanning(),
        "image_processing": test_image_processing(),
        "error_handling": test_error_handling(),
        "different_models": test_different_models()
    }
    
    # Save test results
    results_file = test_results_dir / "test_results.json"
    with open(results_file, 'w') as f:
        json.dump(test_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results.items():
        if isinstance(result, dict) and "success" in result:
            status = "PASS" if result["success"] else "FAIL"
        elif isinstance(result, bool):
            status = "PASS" if result else "FAIL"
        else:
            status = "UNKNOWN"
        
        if status == "PASS":
            passed += 1
        
        print(f"{test_name:20} : {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed. Check the results for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
