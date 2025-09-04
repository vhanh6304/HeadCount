#!/usr/bin/env python3
"""
YOLOv8 Head Counter Implementation
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import time
from utils import draw_boxes, calculate_fps, create_counting_line

class HeadCounter:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.5):
        """
        Initialize the Head Counter
        
        Args:
            model_path (str): Path to YOLOv8 model
            conf_threshold (float): Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Person class ID in COCO dataset
        self.person_class_id = 0
        
        # Tracking variables
        self.track_history = defaultdict(lambda: deque(maxlen=30))
        self.head_count = 0
        self.total_heads_detected = set()
        
        # FPS calculation
        self.fps_counter = deque(maxlen=30)
        self.frame_count = 0
        
        # Video writer
        self.video_writer = None
        
    def detect_heads(self, frame):
        """
        Detect heads/people in frame using YOLOv8
        
        Args:
            frame: Input frame
            
        Returns:
            detections: List of detection results
        """
        # Run YOLOv8 inference
        results = self.model.track(
            frame,
            classes=[self.person_class_id],  # Only detect persons
            conf=self.conf_threshold,
            persist=True,
            verbose=False
        )
        
        return results
    
    def count_heads(self, results, frame):
        """
        Count heads based on detection results
        
        Args:
            results: YOLOv8 detection results
            frame: Current frame
            
        Returns:
            frame: Annotated frame
            current_count: Current head count
        """
        current_count = 0
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            # Get detection data
            boxes = results[0].boxes.xywh.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            current_count = len(boxes)
            
            # Update tracking history and count unique heads
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x, y, w, h = box
                
                # Add to tracking history
                self.track_history[track_id].append((int(x), int(y)))
                
                # Add to total detected heads set
                self.total_heads_detected.add(track_id)
                
                # Draw bounding box and trail
                x1, y1 = int(x - w/2), int(y - h/2)
                x2, y2 = int(x + w/2), int(y + h/2)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw track ID and confidence
                label = f'Head {track_id}: {conf:.2f}'
                cv2.putText(frame, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Draw tracking trail
                points = list(self.track_history[track_id])
                if len(points) > 1:
                    for i in range(1, len(points)):
                        cv2.line(frame, points[i-1], points[i], (0, 0, 255), 2)
        
        return frame, current_count
    
    def add_info_overlay(self, frame, current_count, fps):
        """
        Add information overlay to frame
        
        Args:
            frame: Input frame
            current_count: Current head count
            fps: Current FPS
            
        Returns:
            frame: Frame with overlay
        """
        h, w = frame.shape[:2]
        
        # Create info panel
        info_panel = np.zeros((150, w, 3), dtype=np.uint8)
        
        # Add text information
        cv2.putText(info_panel, f'Current Heads: {current_count}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(info_panel, f'Total Unique Heads: {len(self.total_heads_detected)}', (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(info_panel, f'FPS: {fps:.1f}', (10, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
        cv2.putText(info_panel, 'Press ESC to exit', (10, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Combine frame with info panel
        result_frame = np.vstack([frame, info_panel])
        
        return result_frame
    
    def process_video(self, source=0, save_output=False, output_path='output.mp4', show_results=True):
        """
        Process video stream for head counting
        
        Args:
            source: Video source (0 for webcam, path for video file)
            save_output: Whether to save output video
            output_path: Path for output video
            show_results: Whether to display results
        """
        # Open video source
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise ValueError(f"Error opening video source: {source}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height} @ {fps} FPS")
        
        # Setup video writer if saving
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                output_path, fourcc, fps, (width, height + 150)
            )
            print(f"Saving output to: {output_path}")
        
        print("Starting head counting... Press ESC to exit")
        
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("End of video stream")
                break
            
            # Detect heads
            results = self.detect_heads(frame)
            
            # Count heads and annotate frame
            annotated_frame, current_count = self.count_heads(results, frame)
            
            # Calculate FPS
            fps_current = calculate_fps(self.fps_counter, start_time)
            
            # Add information overlay
            final_frame = self.add_info_overlay(annotated_frame, current_count, fps_current)
            
            # Save frame if required
            if save_output and self.video_writer:
                self.video_writer.write(final_frame)
            
            # Display results
            if show_results:
                cv2.imshow('YOLOv8 Head Counter', final_frame)
                
                # Check for exit
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    break
                elif key == ord('r'):  # Reset counter
                    self.total_heads_detected.clear()
                    self.track_history.clear()
                    print("Counter reset")
            
            self.frame_count += 1
            
            # Print periodic updates
            if self.frame_count % 100 == 0:
                print(f"Processed {self.frame_count} frames, "
                      f"Current: {current_count}, "
                      f"Total unique: {len(self.total_heads_detected)}")
        
        # Cleanup
        cap.release()
        if show_results:
            cv2.destroyAllWindows()
        
        print(f"\nFinal Results:")
        print(f"Total frames processed: {self.frame_count}")
        print(f"Total unique heads detected: {len(self.total_heads_detected)}")
    
    def cleanup(self):
        """Clean up resources"""
        if self.video_writer:
            self.video_writer.release()
        cv2.destroyAllWindows()