#!/usr/bin/env python3
"""
Utility functions for YOLOv8 Head Counter
"""

import cv2
import numpy as np
import time
from collections import deque

def draw_boxes(frame, boxes, track_ids, confidences, class_names=None):
    """
    Draw bounding boxes on frame
    
    Args:
        frame: Input frame
        boxes: List of bounding boxes [x1, y1, x2, y2]
        track_ids: List of tracking IDs
        confidences: List of confidence scores
        class_names: List of class names
        
    Returns:
        frame: Annotated frame
    """
    for i, (box, track_id, conf) in enumerate(zip(boxes, track_ids, confidences)):
        x1, y1, x2, y2 = map(int, box)
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Prepare label
        if class_names and i < len(class_names):
            label = f'{class_names[i]} {track_id}: {conf:.2f}'
        else:
            label = f'Head {track_id}: {conf:.2f}'
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), (0, 255, 0), -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return frame

def calculate_fps(fps_counter, start_time):
    """
    Calculate FPS using rolling average
    
    Args:
        fps_counter: Deque to store frame times
        start_time: Start time of current frame
        
    Returns:
        fps: Current FPS
    """
    end_time = time.time()
    frame_time = end_time - start_time
    
    if frame_time > 0:
        fps_counter.append(1.0 / frame_time)
    
    if len(fps_counter) > 0:
        return sum(fps_counter) / len(fps_counter)
    
    return 0.0

def create_counting_line(frame, line_position=0.5, color=(255, 0, 0), thickness=3):
    """
    Create a counting line on the frame
    
    Args:
        frame: Input frame
        line_position: Position of line (0-1, where 0.5 is center)
        color: Line color (B, G, R)
        thickness: Line thickness
        
    Returns:
        frame: Frame with counting line
        line_y: Y coordinate of the line
    """
    h, w = frame.shape[:2]
    line_y = int(h * line_position)
    
    # Draw horizontal line
    cv2.line(frame, (0, line_y), (w, line_y), color, thickness)
    
    # Add line label
    cv2.putText(frame, 'Counting Line', (10, line_y - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    return frame, line_y

def save_detection_results(detections, output_file='detection_results.txt'):
    """
    Save detection results to file
    
    Args:
        detections: List of detection results
        output_file: Output file path
    """
    with open(output_file, 'w') as f:
        f.write("Detection Results\n")
        f.write("=" * 50 + "\n")
        
        for i, detection in enumerate(detections):
            f.write(f"Frame {i + 1}:\n")
            f.write(f"  Heads detected: {len(detection)}\n")
            
            for j, det in enumerate(detection):
                f.write(f"  Head {j + 1}: Confidence {det['confidence']:.3f}, "
                       f"Box: {det['box']}\n")
            
            f.write("\n")

def resize_frame(frame, target_width=640):
    """
    Resize frame while maintaining aspect ratio
    
    Args:
        frame: Input frame
        target_width: Target width for resizing
        
    Returns:
        resized_frame: Resized frame
    """
    h, w = frame.shape[:2]
    aspect_ratio = h / w
    target_height = int(target_width * aspect_ratio)
    
    resized_frame = cv2.resize(frame, (target_width, target_height), 
                              interpolation=cv2.INTER_AREA)
    
    return resized_frame

def draw_tracking_trail(frame, track_history, track_id, color=(0, 0, 255), thickness=2):
    """
    Draw tracking trail for a specific object
    
    Args:
        frame: Input frame
        track_history: Dictionary containing tracking history
        track_id: ID of the track to draw
        color: Trail color (B, G, R)
        thickness: Trail thickness
        
    Returns:
        frame: Frame with tracking trail
    """
    if track_id in track_history:
        points = list(track_history[track_id])
        
        if len(points) > 1:
            for i in range(1, len(points)):
                if points[i-1] is None or points[i] is None:
                    continue
                cv2.line(frame, points[i-1], points[i], color, thickness)
    
    return frame

def create_heatmap(detections, frame_shape, alpha=0.6):
    """
    Create a heatmap of detection locations
    
    Args:
        detections: List of detection coordinates [(x, y), ...]
        frame_shape: Shape of the frame (height, width)
        alpha: Transparency factor
        
    Returns:
        heatmap: Generated heatmap
    """
    h, w = frame_shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    
    # Create Gaussian kernel for each detection
    for x, y in detections:
        if 0 <= x < w and 0 <= y < h:
            # Create a small Gaussian around the detection point
            kernel_size = 50
            sigma = 15
            
            x_min = max(0, x - kernel_size // 2)
            x_max = min(w, x + kernel_size // 2)
            y_min = max(0, y - kernel_size // 2)
            y_max = min(h, y + kernel_size // 2)
            
            # Create Gaussian kernel
            xx, yy = np.meshgrid(np.arange(x_min, x_max), np.arange(y_min, y_max))
            kernel = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
            
            # Add to heatmap
            heatmap[y_min:y_max, x_min:x_max] += kernel
    
    # Normalize heatmap
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    # Convert to color map
    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    
    return heatmap_colored

def log_detection_stats(frame_count, current_count, total_unique, fps, log_file='stats.log'):
    """
    Log detection statistics
    
    Args:
        frame_count: Current frame number
        current_count: Current head count
        total_unique: Total unique heads detected
        fps: Current FPS
        log_file: Log file path
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    
    with open(log_file, 'a') as f:
        f.write(f"{timestamp}, Frame: {frame_count}, Current: {current_count}, "
               f"Total: {total_unique}, FPS: {fps:.2f}\n")