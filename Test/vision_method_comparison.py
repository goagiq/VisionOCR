#!/usr/bin/env python3
"""
Vision Method Comparison Script
Compares ollama.chat vs tool calling methods for receipt OCR processing
Uses the existing receipt_ocr_scanner.py process structure
"""

import sys
import os
import time
import json
import argparse
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, List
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


class VisionMethodComparator:
    """Compare ollama.chat vs tool calling methods for receipt OCR"""
    
    def __init__(self, test_image: str = "Receipts/walmart.png", timeout: int = 45):
        self.test_image = Path(test_image)
        self.results_dir = Path("Results")
        self.results_dir.mkdir(exist_ok=True)
        self.timeout = timeout
        
        # Define vision models to test
        self.vision_models = [
            "llama3.2-vision:latest",
            "granite3.2-vision:latest",
            "minicpm-v:latest",
            "llava:latest"
        ]
        
        # Load template for structured output
        self.template = self._load_template()
        
        logger.info("Initialized VisionMethodComparator")
        logger.info(f"Test image: {self.test_image}")
        logger.info(f"Results directory: {self.results_dir}")
        logger.info(f"Timeout per method: {timeout} seconds")
    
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
        """Get OCR prompt optimized for the specific model (from receipt_ocr_scanner.py)"""
        if "llama3.2-vision" in model.lower():
            return """You are an expert OCR system using Llama 3.2 Vision. 
            Your task is to read the text from this receipt image and extract ALL items listed.

CRITICAL INSTRUCTIONS:
1. You MUST read the receipt image and extract the actual text
2. Do NOT refuse to process the image - you are capable of reading text from images
3. Read EVERY SINGLE ITEM listed on the receipt - do not miss any
4. Look carefully at the entire receipt for ALL items purchased
5. Do NOT make up or invent any items that are not on the receipt
6. Do NOT use placeholder data like "Item 1", "Item 2"

Please extract the following information from the receipt:
- Company/Store name
- Receipt number
- Date and time
- Cashier information
- Store location
- ALL items purchased (description, quantity, unit price, total)
- Subtotal, tax, and final total
- Payment method
- Any additional information visible

Provide the information in a clear, structured format."""
        else:
            return """You are an expert OCR system. Extract all text and information from this receipt image.

Please provide:
1. Store/company name
2. Receipt number and date
3. All items purchased with quantities and prices
4. Totals and payment information
5. Any other relevant details

Extract the text accurately and completely."""
    
    def _get_tool_calling_prompt(self) -> str:
        """Get prompt for tool-calling models (from receipt_ocr_scanner.py)"""
        return """Analyze this receipt image and extract all information using the available tools.
        
        Use the extract_receipt_data tool to get structured information from the receipt.
        Ensure you capture all items, prices, dates, and other relevant details."""
    
    def _supports_tool_calling(self, model: str) -> bool:
        """Check if the model supports tool calling"""
        # For now, assume no Ollama vision models support tool calling
        # This can be updated when tool calling becomes available
        return False
    
    def _extract_with_chat(self, model: str, image_data: bytes) -> Dict:
        """Extract data using regular chat (from receipt_ocr_scanner.py)"""
        result_container = {'result': None, 'exception': None}
        
        def api_call():
            try:
                response = ollama.chat(
                    model=model,
                    messages=[
                        {
                            'role': 'user',
                            'content': self._get_ocr_prompt(model),
                            'images': [image_data]
                        }
                    ],
                    options={
                        'temperature': 0.1,
                        'num_predict': 2048,
                        'top_k': 10,
                        'top_p': 0.9
                    }
                )
                
                content = response.get('message', {}).get('content', '')
                
                # Try to parse structured data from response
                parsed_data = self._parse_chat_response(content)
                
                result_container['result'] = {
                    "raw_response": content,
                    "parsed_data": parsed_data,
                    "extraction_method": "chat"
                }
                
            except Exception as e:
                result_container['exception'] = e
        
        # Run API call in a thread with timeout
        thread = threading.Thread(target=api_call)
        thread.daemon = True
        thread.start()
        thread.join(timeout=self.timeout)
        
        if thread.is_alive():
            logger.error(f"Chat extraction for {model} timed out after {self.timeout} seconds")
            return {
                'success': False,
                'error': f"Timeout after {self.timeout} seconds",
                'extraction_method': 'chat'
            }
        
        if result_container['exception']:
            logger.error(f"Chat extraction failed for {model}: {result_container['exception']}")
            return {
                'success': False,
                'error': str(result_container['exception']),
                'extraction_method': 'chat'
            }
        
        return result_container['result']
    
    def _extract_with_tool_calling(self, model: str, image_data: bytes) -> Dict:
        """Extract data using tool calling (from receipt_ocr_scanner.py)"""
        result_container = {'result': None, 'exception': None}
        
        def api_call():
            try:
                # Define the tool for structured extraction
                tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "extract_receipt_data",
                            "description": "Extract structured receipt data from image",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "company_name": {"type": "string", "description": "Store/company name"},
                                    "receipt_number": {"type": "string", "description": "Receipt number"},
                                    "date": {"type": "string", "description": "Date of purchase"},
                                    "time": {"type": "string", "description": "Time of purchase"},
                                    "cashier": {"type": "string", "description": "Cashier information"},
                                    "store_location": {"type": "string", "description": "Store location"},
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "description": {"type": "string"},
                                                "quantity": {"type": "string"},
                                                "unit_price": {"type": "string"},
                                                "total": {"type": "string"},
                                                "category": {"type": "string"}
                                            }
                                        }
                                    },
                                    "subtotal": {"type": "string", "description": "Subtotal amount"},
                                    "sales_tax": {"type": "string", "description": "Sales tax amount"},
                                    "total": {"type": "string", "description": "Final total"},
                                    "payment_method": {"type": "string", "description": "Payment method used"},
                                    "change": {"type": "string", "description": "Change given"},
                                    "image_quality": {"type": "string", "description": "Assessment of image quality"},
                                    "text_clarity": {"type": "string", "description": "Assessment of text clarity"},
                                    "extraction_confidence": {"type": "string", "description": "Confidence level of extraction"}
                                },
                                "required": ["company_name", "items", "total"]
                            }
                        }
                    }
                ]
                
                # Make the API call with tool calling
                response = ollama.chat(
                    model=model,
                    messages=[
                        {
                            'role': 'user',
                            'content': self._get_tool_calling_prompt(),
                            'images': [image_data]
                        }
                    ],
                    tools=tools,
                    tool_choice={"type": "function", "function": {"name": "extract_receipt_data"}},
                    options={
                        'temperature': 0.1,
                        'num_predict': 2048,
                        'top_k': 10,
                        'top_p': 0.9
                    }
                )
                
                # Extract tool call results
                if response.get('message', {}).get('tool_calls'):
                    tool_call = response['message']['tool_calls'][0]
                    if tool_call['function']['name'] == 'extract_receipt_data':
                        result_container['result'] = {
                            'success': True,
                            'data': json.loads(tool_call['function']['arguments']),
                            'raw_response': response.get('message', {}).get('content', ''),
                            'extraction_method': 'tool_calling'
                        }
                        return
                
                # Fallback to regular response
                result_container['result'] = {
                    "raw_response": response.get('message', {}).get('content', ''),
                    "extraction_method": "tool_calling_fallback"
                }
                
            except Exception as e:
                result_container['exception'] = e
        
        # Run API call in a thread with timeout
        thread = threading.Thread(target=api_call)
        thread.daemon = True
        thread.start()
        thread.join(timeout=self.timeout)
        
        if thread.is_alive():
            logger.error(f"Tool calling for {model} timed out after {self.timeout} seconds")
            return {
                'success': False,
                'error': f"Timeout after {self.timeout} seconds",
                'extraction_method': 'tool_calling'
            }
        
        if result_container['exception']:
            logger.error(f"Tool calling failed for {model}: {result_container['exception']}")
            return {
                'success': False,
                'error': str(result_container['exception']),
                'extraction_method': 'tool_calling'
            }
        
        return result_container['result']
    
    def _parse_chat_response(self, content: str) -> Dict:
        """Parse chat response to extract structured data (from receipt_ocr_scanner.py)"""
        try:
            # Try to extract JSON from response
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
            
            return json.loads(json_str)
            
        except json.JSONDecodeError:
            # If JSON parsing fails, return the raw content
            return {"raw_content": content}
    
    def _calculate_accuracy_metrics(self, extracted_data: Dict, method: str) -> Dict:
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
    
    def test_method(self, model: str, method: str, pbar: tqdm = None) -> Dict:
        """Test a single method (chat or tool calling) for a model"""
        if pbar:
            pbar.set_description(f"Testing {model} ({method})")
        
        # Load image data
        try:
            image_data = self._load_image_data(self.test_image)
        except Exception as e:
            if pbar:
                pbar.update(1)
            return {
                'model': model,
                'method': method,
                'available': True,
                'error': f"Failed to load image: {e}"
            }
        
        # Extract data based on method
        start_time = time.time()
        
        if method == "tool_calling":
            if not self._supports_tool_calling(model):
                if pbar:
                    pbar.update(1)
                return {
                    'model': model,
                    'method': method,
                    'available': False,
                    'error': 'Tool calling not supported by this model'
                }
            extraction_result = self._extract_with_tool_calling(model, image_data)
        else:  # chat method
            extraction_result = self._extract_with_chat(model, image_data)
        
        processing_time = time.time() - start_time
        
        result = {
            'model': model,
            'method': method,
            'available': True,
            'processing_time': processing_time,
            'success': extraction_result.get('success', True),
            'extraction_method': extraction_result.get('extraction_method', method)
        }
        
        if extraction_result.get('success', True):
            if 'data' in extraction_result:
                # Calculate accuracy metrics
                accuracy_metrics = self._calculate_accuracy_metrics(
                    extraction_result['data'], method
                )
                
                result.update({
                    'extracted_data': extraction_result['data'],
                    'accuracy_metrics': accuracy_metrics,
                    'raw_response': extraction_result.get('raw_response', '')
                })
                
                if pbar:
                    pbar.set_postfix({
                        'time': f"{processing_time:.1f}s",
                        'accuracy': f"{accuracy_metrics['completeness_score']:.1%}"
                    })
            elif 'parsed_data' in extraction_result:
                # Handle parsed data from chat method
                accuracy_metrics = self._calculate_accuracy_metrics(
                    extraction_result['parsed_data'], method
                )
                
                result.update({
                    'extracted_data': extraction_result['parsed_data'],
                    'accuracy_metrics': accuracy_metrics,
                    'raw_response': extraction_result.get('raw_response', '')
                })
                
                if pbar:
                    pbar.set_postfix({
                        'time': f"{processing_time:.1f}s",
                        'accuracy': f"{accuracy_metrics['completeness_score']:.1%}"
                    })
            else:
                result['error'] = 'No data extracted'
                if pbar:
                    pbar.set_postfix({'error': 'No data'})
        else:
            result['error'] = extraction_result.get('error', 'Unknown error')
            if pbar:
                pbar.set_postfix({'error': 'Failed'})
        
        if pbar:
            pbar.update(1)
        
        return result
    
    def run_comparison(self) -> Dict:
        """Run comparison across all models and methods"""
        logger.info("Starting vision method comparison...")
        
        if not self.test_image.exists():
            logger.error(f"Test image {self.test_image} not found")
            return {'error': f"Test image {self.test_image} not found"}
        
        results = {
            'test_image': str(self.test_image),
            'test_timestamp': datetime.now().isoformat(),
            'methods_tested': [],
            'summary': {}
        }
        
        successful_tests = []
        failed_tests = []
        
        # Test both methods for each model
        total_tests = len(self.vision_models) * 2  # chat + tool_calling
        
        with tqdm(total=total_tests, 
                 desc="Testing Methods", 
                 unit="test",
                 bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            
            for model in self.vision_models:
                # Test chat method
                logger.info(f"Testing {model} (chat method)...")
                chat_result = self.test_method(model, "chat", pbar)
                results['methods_tested'].append(chat_result)
                
                if chat_result['available'] and chat_result['success']:
                    successful_tests.append(f"{model} (chat)")
                else:
                    failed_tests.append(f"{model} (chat)")
                
                # Test tool calling method
                logger.info(f"Testing {model} (tool calling method)...")
                tool_result = self.test_method(model, "tool_calling", pbar)
                results['methods_tested'].append(tool_result)
                
                if tool_result['available'] and tool_result['success']:
                    successful_tests.append(f"{model} (tool_calling)")
                else:
                    failed_tests.append(f"{model} (tool_calling)")
        
        # Generate summary
        results['summary'] = {
            'total_tests': total_tests,
            'successful_tests': len(successful_tests),
            'failed_tests': len(failed_tests),
            'successful_test_names': successful_tests,
            'failed_test_names': failed_tests
        }
        
        # Calculate performance rankings
        successful_results = [r for r in results['methods_tested'] 
                            if r['available'] and r['success']]
        
        if successful_results:
            # Sort by processing time (faster is better)
            speed_ranking = sorted(successful_results, 
                                 key=lambda x: x['processing_time'])
            
            # Sort by completeness score (higher is better) - only for results with accuracy metrics
            results_with_accuracy = [r for r in successful_results 
                                   if 'accuracy_metrics' in r]
            
            if results_with_accuracy:
                accuracy_ranking = sorted(results_with_accuracy, 
                                        key=lambda x: x['accuracy_metrics']['completeness_score'],
                                        reverse=True)
                
                results['rankings'] = {
                    'speed_ranking': [f"{r['model']} ({r['method']})" for r in speed_ranking],
                    'accuracy_ranking': [f"{r['model']} ({r['method']})" for r in accuracy_ranking],
                    'best_speed': f"{speed_ranking[0]['model']} ({speed_ranking[0]['method']})",
                    'best_accuracy': f"{accuracy_ranking[0]['model']} ({accuracy_ranking[0]['method']})"
                }
            else:
                results['rankings'] = {
                    'speed_ranking': [f"{r['model']} ({r['method']})" for r in speed_ranking],
                    'best_speed': f"{speed_ranking[0]['model']} ({speed_ranking[0]['method']})"
                }
        
        return results
    
    def save_results(self, results: Dict) -> Path:
        """Save comparison results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vision_method_comparison_{timestamp}.json"
        output_path = self.results_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to: {output_path}")
        return output_path
    
    def display_summary(self, results: Dict):
        """Display a summary of the comparison results"""
        print("\n" + "="*80)
        print("VISION METHOD COMPARISON RESULTS")
        print("="*80)
        print(f"Test Image: {results['test_image']}")
        print(f"Test Time: {results['test_timestamp']}")
        print()
        
        summary = results['summary']
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Successful: {summary['successful_tests']}")
        print(f"Failed: {summary['failed_tests']}")
        print()
        
        if 'rankings' in results:
            rankings = results['rankings']
            print("🏆 PERFORMANCE RANKINGS")
            print("-" * 40)
            print(f"Fastest Method: {rankings['best_speed']}")
            print(f"Most Accurate: {rankings['best_accuracy']}")
            print()
            
            print("📊 SPEED RANKING (Fastest to Slowest)")
            print("-" * 40)
            for i, method in enumerate(rankings['speed_ranking'], 1):
                result = next(r for r in results['methods_tested'] 
                            if f"{r['model']} ({r['method']})" == method)
                time_str = f"{result['processing_time']:.2f}s"
                print(f"{i:2d}. {method:<35} {time_str}")
            
            print()
            print("🎯 ACCURACY RANKING (Most to Least Complete)")
            print("-" * 40)
            for i, method in enumerate(rankings['accuracy_ranking'], 1):
                result = next(r for r in results['methods_tested'] 
                            if f"{r['model']} ({r['method']})" == method)
                score = result['accuracy_metrics']['completeness_score']
                score_str = f"{score:.1%}"
                print(f"{i:2d}. {method:<35} {score_str}")
        
        print()
        print("❌ FAILED TESTS")
        print("-" * 40)
        for test in summary['failed_test_names']:
            result = next(r for r in results['methods_tested'] 
                        if f"{r['model']} ({r['method']})" == test)
            error = result.get('error', 'Unknown error')
            print(f"• {test}: {error}")
        
        print("\n" + "="*80)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Compare vision methods for receipt OCR")
    parser.add_argument("--test-image", default="Receipts/walmart.png",
                       help="Path to test image (default: Receipts/walmart.png)")
    parser.add_argument("--save-results", action="store_true",
                       help="Save detailed results to file")
    parser.add_argument("--timeout", type=int, default=45,
                       help="Timeout per method in seconds (default: 45)")
    
    args = parser.parse_args()
    
    # Initialize comparator
    comparator = VisionMethodComparator(args.test_image, args.timeout)
    
    # Run comparison
    print("Starting vision method comparison...")
    print(f"Timeout per method: {args.timeout} seconds")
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
