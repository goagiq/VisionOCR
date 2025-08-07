# Optimized Receipt OCR Scanner

A fast and efficient receipt analysis system optimized for resource-constrained systems without GPUs. Uses hybrid OCR approach with traditional OCR for speed and vision models for accuracy. Now with PyMuPDF integration for reliable PDF processing.

## 🚀 Features

- **Hybrid OCR Approach**: Traditional OCR for speed, vision models for accuracy
- **PyMuPDF Integration**: Fast and reliable PDF processing (no more hanging!)
- **OpenCV Cropping**: Intelligent white space removal for better processing
- **Resource Optimized**: Designed for systems without GPUs
- **Image Optimization**: Automatic resizing, grayscale conversion, and compression
- **Multiple Model Support**: LLaVa, Llama 3.2 Vision, and other Ollama models
- **Flexible Input**: Process single files or entire directories with glob patterns
- **Comprehensive Reporting**: Detailed JSON reports with metadata

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Ollama** (if not already installed):
   ```bash
   # Follow instructions at https://ollama.ai
   ```

3. **Pull Vision Model** (recommended):
   ```bash
   ollama pull llava:latest
   ```

## 🚀 Usage

### Basic Usage
```bash
# Process all files in Receipts directory
python receipt_ocr_scanner.py

# Process specific file
python receipt_ocr_scanner.py --input Receipts/french.pdf

# Process all PDF files
python receipt_ocr_scanner.py --input "Receipts/*.pdf"

# Process all image files
python receipt_ocr_scanner.py --input "Receipts/*.png"
```

### Advanced Usage
```bash
# Use different model
python receipt_ocr_scanner.py --input "Receipts/*" --model llama3.2-vision:latest

# Custom settings
python receipt_ocr_scanner.py --input "Receipts/*" --max-image-size 600 --use-grayscale

# Disable hybrid OCR
python receipt_ocr_scanner.py --input "Receipts/*" --no-hybrid-ocr

# Verbose logging
python receipt_ocr_scanner.py --input "Receipts/*" --verbose
```

### Command Line Options
- `--input`: Input file or glob pattern (default: ./Receipts/*)
- `--model`: Vision model to use (default: llava:7b)
- `--output-dir`: Output directory (default: ./Reports)
- `--max-image-size`: Maximum image dimension (default: 800)
- `--use-grayscale`: Convert to grayscale (default: True)
- `--hybrid-ocr`: Use traditional OCR first (default: True)
- `--compression-quality`: JPEG quality 1-100 (default: 85)
- `--verbose`: Enable verbose logging

## 📁 Project Structure

```
OCR-VLM/
├── receipt_ocr_scanner.py        # Primary entry point (master script)
├── src/                          # Source code and utilities
│   ├── advanced_ocr_enhancement.py      # Advanced OCR system
│   ├── quick_start_advanced_ocr.py      # Quick start for advanced system
│   └── ADVANCED_OCR_ENHANCEMENT_GUIDE.md
├── Template/                     # Model templates
│   └── llama3.2-vision_template.json
├── Test/                         # Test scripts
│   ├── test_receipt_ocr_scanner.py      # Main scanner tests
│   ├── test_vision_model_fix.py         # Vision model tests
│   ├── convert_pdf_pymupdf.py           # PDF conversion test
│   ├── test_advanced_ocr_enhancement.py # Advanced system tests
│   ├── vision_method_comparison.py      # Method comparison
│   └── vision_model_comparison.py       # Model comparison
├── Receipts/                     # Input receipt images and PDFs
├── Reports/                      # Output reports
├── requirements.txt              # Basic dependencies
├── requirements_advanced_ocr.txt # Advanced system dependencies
└── README.md                     # This file
```

## 📊 Output Files

For each processed receipt, the system generates:

1. **JSON Report** (`{receipt}_{model}_optimized_{timestamp}.json`):
   - Complete extraction results
   - Processing metadata
   - Optimization settings used
   - Performance statistics

2. **Bulk Scan Summary** (`bulk_scan_summary_{model}_optimized_{timestamp}.json`):
   - Overall processing statistics
   - Success/failure rates
   - Performance metrics
   - Optimization effectiveness

## 🔧 Optimization Features

- **PyMuPDF Integration**: Fast and reliable PDF processing without hanging
- **OpenCV Cropping**: Intelligent white space removal for better content detection
- **Image Resizing**: Automatically resize large images for faster processing
- **Grayscale Conversion**: Convert to grayscale for text-heavy receipts
- **JPEG Compression**: Optimize image size while maintaining quality
- **Hybrid OCR**: Use traditional OCR for simple receipts, vision models for complex ones
- **Resource Management**: Designed for systems without dedicated GPUs

## 📈 Performance

The optimized scanner provides:
- **Faster Processing**: Traditional OCR for simple receipts (2-5 seconds)
- **Reliable PDF Processing**: PyMuPDF eliminates hanging issues
- **Accurate Results**: Vision models for complex receipts
- **Resource Efficiency**: Optimized for CPU-only systems
- **Bulk Processing**: Efficient batch processing of multiple files

## 🧪 Testing

Run tests to verify functionality:
```bash
# Test basic functionality
python Test/test_receipt_ocr_scanner.py

# Test vision model integration
python Test/test_vision_model_fix.py

# Test PDF conversion
python Test/convert_pdf_pymupdf.py

# Test advanced OCR system
python Test/test_advanced_ocr_enhancement.py
```

## 📝 Logging

The system generates detailed logs including:
- Processing times
- Optimization statistics
- Success/failure rates
- Performance metrics
- PDF processing details

## 🔄 Recent Updates

- **Simplified Interface**: Replaced `--single-file` with flexible `--input` argument
- **PyMuPDF Integration**: Replaced problematic `pdf2image` with fast PyMuPDF
- **OpenCV Cropping**: Added intelligent white space removal for PDFs
- **Glob Pattern Support**: Process single files or entire directories
- **Project Cleanup**: Removed outdated files and archive directories
- **Streamlined Structure**: Clean, focused project organization

## 🎯 Supported Models

- **LLaVa**: `llava:latest`, `llava:7b`, `llava:13b`
- **Llama 3.2 Vision**: `llama3.2-vision:latest`
- **MiniCPM-V**: `minicpm-v:latest`
- **Granite 3.2 Vision**: `granite3.2-vision:latest`

## 📋 Supported Formats

- **Images**: PNG, JPG, JPEG, TIFF, BMP
- **PDFs**: All PDF formats (text-based and image-based)
- **Processing**: Automatic format detection and appropriate processing

## 🎯 Two Systems in One

This project contains two OCR systems:

1. **Main Receipt Scanner** (`receipt_ocr_scanner.py`):
   - Optimized for receipt processing
   - PyMuPDF + OpenCV integration
   - Hybrid OCR approach
   - Simple command-line interface

2. **Advanced OCR System** (`src/advanced_ocr_enhancement.py`):
   - Machine learning enhanced
   - Ensemble methods
   - Benchmarking capabilities
   - Quality prediction
