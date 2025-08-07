#!/usr/bin/env python3
"""
PyMuPDF PDF to PNG Converter - Fast and Reliable
"""

import sys
import fitz  # PyMuPDF
import cv2
import numpy as np
from pathlib import Path

def crop_receipt_content(image):
    """Crop receipt content using OpenCV - Conservative approach"""
    # Convert to grayscale for better edge detection
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Apply more conservative threshold to preserve content
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    
    # Use morphological operations to connect nearby text
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("⚠ No content found to crop")
        return image
    
    # Find contours with significant area (filter out noise)
    significant_contours = [c for c in contours if cv2.contourArea(c) > 1000]
    
    if not significant_contours:
        print("⚠ No significant content found to crop")
        return image
    
    # Find the largest contour (likely the receipt)
    largest_contour = max(significant_contours, key=cv2.contourArea)
    
    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add generous padding to preserve content
    padding = 50
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(image.shape[1] - x, w + 2 * padding)
    h = min(image.shape[0] - y, h + 2 * padding)
    
    # Crop the image
    cropped = image[y:y+h, x:x+w]
    
    print(f"✓ Cropped from {image.shape[1]}x{image.shape[0]} to {cropped.shape[1]}x{cropped.shape[0]}")
    return cropped

def main():
    print("Converting French PDF to PNG using PyMuPDF...")
    
    pdf_path = Path("Receipts/french.pdf")
    if not pdf_path.exists():
        print(f"PDF file not found: {pdf_path}")
        sys.exit(1)
    
    try:
        # Open PDF with PyMuPDF
        print("Opening PDF with PyMuPDF...")
        doc = fitz.open(pdf_path)
        
        if len(doc) == 0:
            print("✗ PDF has no pages")
            sys.exit(1)
        
        # Get first page
        page = doc[0]
        print(f"✓ PDF loaded: {len(doc)} pages")
        
        # Convert page to image with high resolution
        mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
        pix = page.get_pixmap(matrix=mat)
        
        # Convert to PIL format
        img_data = pix.tobytes("png")
        
        # Convert to OpenCV format
        nparr = np.frombuffer(img_data, np.uint8)
        opencv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        print(f"✓ PDF converted: {opencv_img.shape[1]}x{opencv_img.shape[0]} pixels")
        
        # Crop receipt content
        cropped_img = crop_receipt_content(opencv_img)
        
        # Save as PNG
        output_path = Path("Receipts/french.png")
        cv2.imwrite(str(output_path), cropped_img)
        
        file_size = output_path.stat().st_size
        print(f"✓ Saved: {output_path} ({file_size/1024:.1f} KB)")
        
        # Clean up immediately
        doc.close()
        del pix
        del opencv_img
        del cropped_img
        
        print("✅ Conversion completed successfully")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
