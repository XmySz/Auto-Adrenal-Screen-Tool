"""
    Script to calculate adrenal gland volumes from CT segmentation masks.
    Supports both single file and batch processing.
"""

import argparse
import json
import os
import glob
import SimpleITK as sitk
import numpy as np
from pathlib import Path


def calculate_volume_from_mask(mask_path, split_position=256):
    """
    Calculate volumes for left, right, and total adrenal glands.

    Args:
        mask_path (str): Path to the segmentation mask file (NIfTI format)
        split_position (int): Z-axis position to split left and right sides (default: 256)

    Returns:
        dict: Dictionary containing left_volume, right_volume, and total_volume in mm³
    """
    # Read the mask image
    mask_image = sitk.ReadImage(mask_path)
    mask_array = sitk.GetArrayFromImage(mask_image)

    # Get spacing information (in mm)
    spacing = mask_image.GetSpacing()  # (x, y, z)
    voxel_volume = spacing[0] * spacing[1] * spacing[2]  # Volume of one voxel in mm³

    print(f"Processing: {mask_path}")
    print(f"Image shape: {mask_array.shape}")
    print(f"Spacing (mm): {spacing}")
    print(f"Voxel volume (mm³): {voxel_volume:.4f}")

    # Split left and right based on z-axis position
    # Left side: [:, :, :split_position]
    # Right side: [:, :, split_position:]
    left_mask = mask_array[:, :, :split_position]
    right_mask = mask_array[:, :, split_position:]

    # Count non-zero voxels (assuming binary mask or label > 0)
    left_voxel_count = np.sum(left_mask > 0)
    right_voxel_count = np.sum(right_mask > 0)
    total_voxel_count = np.sum(mask_array > 0)

    # Calculate volumes in mm³
    left_volume = left_voxel_count * voxel_volume
    right_volume = right_voxel_count * voxel_volume
    total_volume = total_voxel_count * voxel_volume

    print(f"Left voxels: {left_voxel_count}, Volume: {left_volume:.2f} mm³")
    print(f"Right voxels: {right_voxel_count}, Volume: {right_volume:.2f} mm³")
    print(f"Total voxels: {total_voxel_count}, Volume: {total_volume:.2f} mm³")

    return {
        'left_volume_mm3': round(left_volume, 2),
        'right_volume_mm3': round(right_volume, 2),
        'total_volume_mm3': round(total_volume, 2),
        'left_voxel_count': int(left_voxel_count),
        'right_voxel_count': int(right_voxel_count),
        'total_voxel_count': int(total_voxel_count),
        'spacing_mm': [float(s) for s in spacing],
        'split_position': split_position
    }


def process_single_file(mask_path, output_json, split_position=256):
    """
    Process a single mask file and save results to JSON.

    Args:
        mask_path (str): Path to the mask file
        output_json (str): Path to save the output JSON file
        split_position (int): Z-axis position to split left and right sides
    """
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    # Calculate volumes
    volumes = calculate_volume_from_mask(mask_path, split_position)

    # Add file information
    volumes['mask_file'] = os.path.basename(mask_path)
    volumes['mask_path'] = os.path.abspath(mask_path)

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_json)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(volumes, f, indent=4)

    print(f"\nResults saved to: {output_json}\n")


def process_batch(mask_dir, output_dir, mask_pattern="*.nii.gz", split_position=256):
    """
    Process multiple mask files in batch mode.

    Args:
        mask_dir (str): Directory containing mask files
        output_dir (str): Directory to save output JSON files
        mask_pattern (str): File pattern to match mask files (default: "*.nii.gz")
        split_position (int): Z-axis position to split left and right sides
    """
    if not os.path.exists(mask_dir):
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Find all mask files
    search_pattern = os.path.join(mask_dir, mask_pattern)
    mask_files = glob.glob(search_pattern)

    if not mask_files:
        print(f"No mask files found matching pattern: {search_pattern}")
        return

    print(f"Found {len(mask_files)} mask files to process\n")
    print("=" * 80)

    # Process each file
    results_summary = []
    for i, mask_path in enumerate(mask_files, 1):
        print(f"\n[{i}/{len(mask_files)}] Processing: {os.path.basename(mask_path)}")
        print("-" * 80)

        try:
            # Calculate volumes
            volumes = calculate_volume_from_mask(mask_path, split_position)

            # Add file information
            volumes['mask_file'] = os.path.basename(mask_path)
            volumes['mask_path'] = os.path.abspath(mask_path)

            # Generate output filename
            base_name = os.path.splitext(os.path.splitext(os.path.basename(mask_path))[0])[0]
            output_json = os.path.join(output_dir, f"{base_name}_volumes.json")

            # Save to JSON
            with open(output_json, 'w') as f:
                json.dump(volumes, f, indent=4)

            print(f"Results saved to: {output_json}")

            # Add to summary
            results_summary.append({
                'file': os.path.basename(mask_path),
                'left_volume_mm3': volumes['left_volume_mm3'],
                'right_volume_mm3': volumes['right_volume_mm3'],
                'total_volume_mm3': volumes['total_volume_mm3'],
                'status': 'success'
            })

        except Exception as e:
            print(f"Error processing {mask_path}: {str(e)}")
            results_summary.append({
                'file': os.path.basename(mask_path),
                'status': 'failed',
                'error': str(e)
            })

    # Save batch summary
    summary_path = os.path.join(output_dir, 'batch_summary.json')
    with open(summary_path, 'w') as f:
        json.dump({
            'total_files': len(mask_files),
            'successful': sum(1 for r in results_summary if r['status'] == 'success'),
            'failed': sum(1 for r in results_summary if r['status'] == 'failed'),
            'results': results_summary
        }, f, indent=4)

    print("\n" + "=" * 80)
    print(f"\nBatch processing complete!")
    print(f"Processed {len(mask_files)} files")
    print(f"Summary saved to: {summary_path}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate adrenal gland volumes from CT segmentation masks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file processing
  python calculate_volume.py \\
    --mask_path /path/to/output_masks/Patient001.nii.gz \\
    --output_json /path/to/volumes/Patient001_volumes.json

  # Batch processing
  python calculate_volume.py \\
    --batch \\
    --mask_dir /path/to/output_masks \\
    --output_dir /path/to/volumes \\
    --mask_pattern "*.nii.gz"

  # Custom split position (default is 256)
  python calculate_volume.py \\
    --mask_path /path/to/mask.nii.gz \\
    --output_json /path/to/output.json \\
    --split_position 300
        """
    )

    # Mode selection
    parser.add_argument('--batch', action='store_true',
                        help='Enable batch processing mode')

    # Single file mode arguments
    parser.add_argument('--mask_path', type=str,
                        help='Path to the input mask file (for single file mode)')
    parser.add_argument('--output_json', type=str,
                        help='Path to the output JSON file (for single file mode)')

    # Batch mode arguments
    parser.add_argument('--mask_dir', type=str,
                        help='Directory containing mask files (for batch mode)')
    parser.add_argument('--output_dir', type=str,
                        help='Directory to save output JSON files (for batch mode)')
    parser.add_argument('--mask_pattern', type=str, default='*.nii.gz',
                        help='File pattern to match mask files (default: *.nii.gz)')

    # Common arguments
    parser.add_argument('--split_position', type=int, default=256,
                        help='Z-axis position to split left and right sides (default: 256)')

    args = parser.parse_args()

    # Validate arguments
    if args.batch:
        # Batch mode
        if not args.mask_dir or not args.output_dir:
            parser.error("Batch mode requires --mask_dir and --output_dir")
        process_batch(args.mask_dir, args.output_dir, args.mask_pattern, args.split_position)
    else:
        # Single file mode
        if not args.mask_path or not args.output_json:
            parser.error("Single file mode requires --mask_path and --output_json")
        process_single_file(args.mask_path, args.output_json, args.split_position)


if __name__ == '__main__':
    main()