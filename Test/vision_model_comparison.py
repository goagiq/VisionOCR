#!/usr/bin/env python3
"""
Vision Model Comparison Script
Compares multiple Ollama vision models for receipt OCR processing
"""

import sys
import os
import time
import json
import argparse
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict
import logging
from tqdm import tqdm

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    import ollama
except ImportError:
    print("Error: ollama package not found. Install with: pip install ollama")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TimeoutError(Exception):
    """Custom timeout exception"""
    pass


def timeout_handler():
    """Thread-based timeout handler"""
    raise TimeoutError("Operation timed out")


class VisionModelComparator:
    """Compare multiple vision models for receipt OCR processing"""
    
    def __init__(self, test_image: str = "Receipts/walmart.png", timeout: int = 30):
        self.test_image = Path(test_image)
        self.results_dir = Path("Results")
        self.results_dir.mkdir(exist_ok=True)
        self.timeout = timeout
        
        # Define vision models to test (using available models)
        self.vision_models = [
            "granite3.2-vision:latest",
            "minicpm-v:latest",
            "bakllava:latest",
            "llava:latest"
        ]
        
        # Load template for structured output
        self.template = self._load_template()
        
        logger.info("Initialized VisionModelComparator")
        logger.info(f"Test image: {self.test_image}")
        logger.info(f"Results directory: {self.results_dir}")
        logger.info(f"Timeout per model: {timeout} seconds")
    
    def _load_template(self) -> Dict:
        """Load the receipt template for structured output"""
        template_path = Path("Template/llama3.2-vision_template.json")
        if template_path.exists():
            try:
                with open(template_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load template: {e}")
        
        # Default template if file not found
        return {
            "Company Name": "",
            "Receipt Number": "",
            "Date": "",
            "Time": "",
            "Cashier": "",
            "Store Location": "",
            "Items": [],
            "Subtotal": "",
            "Sales Tax": "",
            "Total": "",
            "Payment Method": "",
            "Change": "",
            "Processing Notes": {
                "Image Quality": "",
                "Text Clarity": "",
                "Layout Complexity": "",
                "Extraction Confidence": ""
            }
        }
    
    def _load_image_data(self, image_path: Path) -> bytes:
        """Load image data as bytes for LLM processing"""
        try:
            with open(image_path, 'rb') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise
    
    def _get_ocr_prompt(self, model: str) -> str:
        """Get OCR prompt optimized for the specific model"""
        base_prompt = """
You are an expert receipt OCR system. Analyze the provided receipt image and extract all relevant information.

Please extract the following information in JSON format:
- Company Name
- Receipt Number  
- Date and Time
- Cashier information
- Store Location
- All items with description, quantity, unit price, and total
- Subtotal, Sales Tax, and Total amounts
- Payment Method
- Change given

Template structure:
{template}

Important:
1. Extract ALL text visible in the image
2. Maintain accuracy - if uncertain, mark as "unclear" or "not visible"
3. Return ONLY valid JSON format
4. Include processing notes about image quality and extraction confidence
5. If items are listed, include each item with full details

Please analyze the receipt and provide the extracted data in the specified JSON format.
""".format(template=json.dumps(self.template, indent=2))
        return base_prompt
    
    def _extract_with_model(self, model: str, image_data: bytes) -> Dict:
        """Extract receipt data using specified vision model with timeout"""
        result_container = {'result': None, 'exception': None}
        
        def api_call():
            try:
                prompt = self._get_ocr_prompt(model)
                
                # Make API call to Ollama
                response = ollama.chat(
                    model=model,
                    messages=[
                        {
                            'role': 'user',
                            'content': prompt,
                            'images': [image_data]
                        }
                    ],
                    options={
                        'temperature': 0.1,  # Low temperature for consistent results
                        'num_predict': 2048,  # Reasonable token limit
                        'top_k': 10,
                        'top_p': 0.9
                    }
                )
                
                content = response['message']['content']
                
                # Try to parse JSON response
                try:
                    # Extract JSON from response (handle markdown code blocks)
                    if '```json' in content:
                        json_start = content.find('```json') + 7
                        json_end = content.find('```', json_start)
                        json_str = content[json_start:json_end].strip()
                    elif '```' in content:
                        json_start = content.find('```') + 3
                        json_end = content.find('```', json_start)
                        json_str = content[json_start:json_end].strip()
                    else:
                        json_str = content.strip()
                    
                    result = json.loads(json_str)
                    result_container['result'] = {
                        'success': True,
                        'data': result,
                        'raw_response': content,
                        'extraction_method': 'vision_model'
                    }
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON parsing failed for {model}: {e}")
                    result_container['result'] = {
                        'success': False,
                        'error': f"JSON parsing failed: {e}",
                        'raw_response': content,
                        'extraction_method': 'vision_model'
                    }
                    
            except Exception as e:
                result_container['exception'] = e
        
        # Run API call in a thread with timeout
        thread = threading.Thread(target=api_call)
        thread.daemon = True
        thread.start()
        thread.join(timeout=self.timeout)
        
        if thread.is_alive():
            logger.error(f"Model {model} timed out after {self.timeout} seconds")
            return {
                'success': False,
                'error': f"Timeout after {self.timeout} seconds",
                'extraction_method': 'vision_model'
            }
        
        if result_container['exception']:
            logger.error(f"Error with model {model}: {result_container['exception']}")
            return {
                'success': False,
                'error': str(result_container['exception']),
                'extraction_method': 'vision_model'
            }
        
        return result_container['result']
    
    def _check_model_availability(self, model: str) -> bool:
        """Check if a model is available in Ollama"""
        try:
            # Try to list models and check if the specified model exists
            models = ollama.list()
            available_models = [m['name'] for m in models['models']]
            return model in available_models
        except Exception as e:
            logger.warning(f"Could not check model availability for {model}: {e}")
            # If we can't check, assume it's available and let the API call fail
            return True
    
    def _calculate_accuracy_metrics(self, extracted_data: Dict, model: str) -> Dict:
        """Calculate accuracy metrics for extracted data"""
        metrics = {
            'fields_extracted': 0,
            'total_fields': 0,
            'completeness_score': 0.0,
            'quality_indicators': {}
        }
        
        # Define key fields to check
        key_fields = [
            'Company Name', 'Receipt Number', 'Date', 'Time', 
            'Cashier', 'Store Location', 'Subtotal', 'Sales Tax', 
            'Total', 'Payment Method', 'Items'
        ]
        
        total_fields = len(key_fields)
        extracted_fields = 0
        
        for field in key_fields:
            if field in extracted_data:
                value = extracted_data[field]
                if value and value != "" and value != []:
                    extracted_fields += 1
                    metrics['quality_indicators'][field] = 'present'
                else:
                    metrics['quality_indicators'][field] = 'empty'
            else:
                metrics['quality_indicators'][field] = 'missing'
        
        metrics['fields_extracted'] = extracted_fields
        metrics['total_fields'] = total_fields
        metrics['completeness_score'] = extracted_fields / total_fields if total_fields > 0 else 0.0
        
        return metrics
    
    def test_model(self, model: str, pbar: tqdm = None) -> Dict:
        """Test a single vision model"""
        if pbar:
            pbar.set_description(f"Testing {model}")
        
        # Check model availability
        if not self._check_model_availability(model):
            logger.warning(f"Model {model} not available, skipping...")
            if pbar:
                pbar.update(1)
            return {
                'model': model,
                'available': False,
                'error': 'Model not available in Ollama'
            }
        
        # Load image data
        try:
            image_data = self._load_image_data(self.test_image)
        except Exception as e:
            if pbar:
                pbar.update(1)
            return {
                'model': model,
                'available': True,
                'error': f"Failed to load image: {e}"
            }
        
        # Extract data
        start_time = time.time()
        extraction_result = self._extract_with_model(model, image_data)
        processing_time = time.time() - start_time
        
        result = {
            'model': model,
            'available': True,
            'processing_time': processing_time,
            'success': extraction_result['success'],
            'extraction_method': extraction_result['extraction_method']
        }
        
        if extraction_result['success']:
            # Calculate accuracy metrics
            accuracy_metrics = self._calculate_accuracy_metrics(
                extraction_result['data'], model
            )
            
            result.update({
                'extracted_data': extraction_result['data'],
                'accuracy_metrics': accuracy_metrics,
                'raw_response': extraction_result['raw_response']
            })
            
            if pbar:
                pbar.set_postfix({
                    'time': f"{processing_time:.1f}s",
                    'accuracy': f"{accuracy_metrics['completeness_score']:.1%}"
                })
        else:
            result['error'] = extraction_result['error']
            if pbar:
                pbar.set_postfix({'error': 'Failed'})
        
        if pbar:
            pbar.update(1)
        
        return result
    
    def run_comparison(self) -> Dict:
        """Run comparison across all available vision models"""
        logger.info("Starting vision model comparison...")
        
        if not self.test_image.exists():
            logger.error(f"Test image {self.test_image} not found")
            return {'error': f"Test image {self.test_image} not found"}
        
        results = {
            'test_image': str(self.test_image),
            'test_timestamp': datetime.now().isoformat(),
            'models_tested': [],
            'summary': {}
        }
        
        successful_models = []
        failed_models = []
        
        # Use tqdm for progress bar
        with tqdm(total=len(self.vision_models), 
                 desc="Testing Models", 
                 unit="model",
                 bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            
            for model in self.vision_models:
                logger.info(f"Testing {model}...")
                result = self.test_model(model, pbar)
                results['models_tested'].append(result)
                
                if result['available'] and result['success']:
                    successful_models.append(model)
                else:
                    failed_models.append(model)
        
        # Generate summary
        results['summary'] = {
            'total_models': len(self.vision_models),
            'successful_models': len(successful_models),
            'failed_models': len(failed_models),
            'successful_model_names': successful_models,
            'failed_model_names': failed_models
        }
        
        # Calculate performance rankings
        successful_results = [r for r in results['models_tested'] 
                            if r['available'] and r['success']]
        
        if successful_results:
            # Sort by processing time (faster is better)
            speed_ranking = sorted(successful_results, 
                                 key=lambda x: x['processing_time'])
            
            # Sort by completeness score (higher is better)
            accuracy_ranking = sorted(successful_results, 
                                    key=lambda x: x['accuracy_metrics']['completeness_score'],
                                    reverse=True)
            
            results['rankings'] = {
                'speed_ranking': [r['model'] for r in speed_ranking],
                'accuracy_ranking': [r['model'] for r in accuracy_ranking],
                'best_speed': speed_ranking[0]['model'],
                'best_accuracy': accuracy_ranking[0]['model']
            }
        
        return results
    
    def save_results(self, results: Dict) -> Path:
        """Save comparison results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vision_model_comparison_{timestamp}.json"
        output_path = self.results_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to: {output_path}")
        return output_path
    
    def display_summary(self, results: Dict):
        """Display a summary of the comparison results"""
        print("\n" + "="*80)
        print("VISION MODEL COMPARISON RESULTS")
        print("="*80)
        print(f"Test Image: {results['test_image']}")
        print(f"Test Time: {results['test_timestamp']}")
        print()
        
        summary = results['summary']
        print(f"Total Models Tested: {summary['total_models']}")
        print(f"Successful: {summary['successful_models']}")
        print(f"Failed: {summary['failed_models']}")
        print()
        
        if 'rankings' in results:
            rankings = results['rankings']
            print("🏆 PERFORMANCE RANKINGS")
            print("-" * 40)
            print(f"Fastest Model: {rankings['best_speed']}")
            print(f"Most Accurate: {rankings['best_accuracy']}")
            print()
            
            print("📊 SPEED RANKING (Fastest to Slowest)")
            print("-" * 40)
            for i, model in enumerate(rankings['speed_ranking'], 1):
                result = next(r for r in results['models_tested'] if r['model'] == model)
                time_str = f"{result['processing_time']:.2f}s"
                print(f"{i:2d}. {model:<25} {time_str}")
            
            print()
            print("🎯 ACCURACY RANKING (Most to Least Complete)")
            print("-" * 40)
            for i, model in enumerate(rankings['accuracy_ranking'], 1):
                result = next(r for r in results['models_tested'] if r['model'] == model)
                score = result['accuracy_metrics']['completeness_score']
                score_str = f"{score:.1%}"
                print(f"{i:2d}. {model:<25} {score_str}")
        
        print()
        print("❌ FAILED MODELS")
        print("-" * 40)
        for model in summary['failed_model_names']:
            result = next(r for r in results['models_tested'] if r['model'] == model)
            error = result.get('error', 'Unknown error')
            print(f"• {model}: {error}")
        
        print("\n" + "="*80)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Compare vision models for receipt OCR")
    parser.add_argument("--test-image", default="Receipts/walmart.png",
                       help="Path to test image (default: Receipts/walmart.png)")
    parser.add_argument("--save-results", action="store_true",
                       help="Save detailed results to file")
    parser.add_argument("--timeout", type=int, default=30,
                       help="Timeout per model in seconds (default: 30)")
    
    args = parser.parse_args()
    
    # Initialize comparator
    comparator = VisionModelComparator(args.test_image, args.timeout)
    
    # Run comparison
    print("Starting vision model comparison...")
    print(f"Timeout per model: {args.timeout} seconds")
    print()
    
    results = comparator.run_comparison()
    
    if 'error' in results:
        print(f"Error: {results['error']}")
        return
    
    # Display summary
    comparator.display_summary(results)
    
    # Save results if requested
    if args.save_results:
        output_path = comparator.save_results(results)
        print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
