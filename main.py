#!/usr/bin/env python3
"""
YOLOv8 Head Counter - Main Application
"""

import argparse
import cv2
import sys
from pathlib import Path
from head_counter import HeadCounter

def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Head Counter')
    parser.add_argument('--source', type=str, default='0', 
                       help='Source: 0 for webcam, path to video file, or RTSP URL')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLOv8 model path (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (0-1)')
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output/head_count_output.mp4',
                       help='Output video path')
    parser.add_argument('--show', action='store_true', default=True,
                       help='Display results')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize head counter
    counter = HeadCounter(
        model_path=args.model,
        conf_threshold=args.conf
    )
    
    # Process source
    if args.source == '0':
        source = 0  # Webcam
    elif args.source.isdigit():
        source = int(args.source)  # Camera index
    else:
        source = args.source  # Video file or RTSP URL
    
    try:
        counter.process_video(
            source=source,
            save_output=args.save,
            output_path=args.output,
            show_results=args.show
        )
    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        counter.cleanup()

if __name__ == "__main__":
    main()