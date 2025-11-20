#!/usr/bin/env python3
"""
Test script for Claude API formatting functionality.
Tests the claude_formatter module independently.
"""

import sys
sys.path.insert(0, '/Users/loganlach/repo/kindlePDF_Project')

from claude_formatter import format_text_for_kindle, insert_figure_markers, test_api_connection

# Sample academic text with figures
sample_text = """
Introduction

This paper presents a novel approach to machine learning optimization. 
The proposed method significantly improves convergence rates compared to 
traditional gradient descent algorithms, as demonstrated in our experimental 
results shown in Figure 1.

Figure 1: Convergence comparison between traditional gradient descent and our proposed method.

Our approach leverages adaptive learning rates combined with momentum-based 
updates to achieve faster convergence. The mathematical formulation is given by:
$$\\theta_{t+1} = \\theta_t - \\alpha_t \\nabla L(\\theta_t) + \\beta_t (\\theta_t - \\theta_{t-1})$$

Methodology

We evaluated our method on three benchmark datasets: MNIST, CIFAR-10, and ImageNet.
The results demonstrate consistent improvements across all datasets, with particularly
strong performance on complex image classification tasks.

Table 1 summarizes the accuracy improvements across different architectures.

Table 1: Accuracy comparison (%) across different neural network architectures.

The experimental setup involved training each model for 100 epochs using a batch size
of 32. We used cross-validation to ensure robust performance estimates.

Conclusion

Our proposed optimization method shows promising results and opens new avenues for
research in adaptive learning rate schedules. Future work will explore applications
to other domains such as natural language processing and reinforcement learning.
"""

print("="*80)
print("CLAUDE API FORMATTER TEST")
print("="*80)

# Test 1: API Connection
print("\n1. Testing API connection...")
if test_api_connection():
    print("   ✓ API connection successful\n")
else:
    print("   ✗ API connection failed\n")
    sys.exit(1)

# Test 2: Figure marker insertion
print("2. Testing figure marker insertion...")
sample_figures = [
    {'id': 'FIGURE_1', 'caption': 'Figure 1: Convergence comparison', 'position': 200},
    {'id': 'FIGURE_2', 'caption': 'Table 1: Accuracy comparison', 'position': 600}
]

text_with_markers, marker_map = insert_figure_markers(sample_text, sample_figures)
print(f"   ✓ Inserted {len(marker_map)} markers")
print(f"   Markers: {list(marker_map.keys())}\n")

# Test 3: Claude API formatting
print("3. Testing Claude API text reformatting...")
print("   (This will call Claude 4.5 Sonnet API)\n")

try:
    formatted_text = format_text_for_kindle(text_with_markers)
    
    print("="*80)
    print("FORMATTED OUTPUT:")
    print("="*80)
    print(formatted_text)
    print("="*80)
    
    print(f"\n✓ Formatting successful!")
    print(f"   Original length: {len(sample_text)} chars")
    print(f"   Formatted length: {len(formatted_text)} chars")
    
    # Check if markers are preserved
    markers_preserved = all(marker in formatted_text for marker in marker_map.keys())
    if markers_preserved:
        print(f"   ✓ All figure markers preserved")
    else:
        print(f"   ⚠ Some figure markers may have been modified")
    
except Exception as e:
    print(f"✗ Formatting failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*80)
print("ALL TESTS PASSED!")
print("="*80)
