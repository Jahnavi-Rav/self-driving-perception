import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50
from scipy.ndimage import label

class ObjectDetector:
    """YOLOv5-based object detection for autonomous vehicles."""
    
    def __init__(self, model_path='yolov5s.pt', conf_threshold=0.5):
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)
        self.conf_threshold = conf_threshold
        self.classes = ['car', 'truck', 'bus', 'person', 'bicycle', 'motorcycle', 
                       'traffic_light', 'stop_sign']
    
    def detect(self, image):
        """Detect objects in image and return bounding boxes."""
        results = self.model(image)
        detections = results.pandas().xyxy[0]
        return detections[detections['confidence'] > self.conf_threshold]

class LaneDetector:
    """Computer vision-based lane detection system."""
    
    def __init__(self):
        self.prev_left_fit = None
        self.prev_right_fit = None
    
    def region_of_interest(self, image):
        """Apply region mask to focus on road area."""
        height, width = image.shape[:2]
        vertices = np.array([[
            (0, height),
            (width // 2 - 50, height // 2 + 60),
            (width // 2 + 50, height // 2 + 60),
            (width, height)
        ]], dtype=np.int32)
        
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, vertices, 255)
        return cv2.bitwise_and(image, mask)
    
    def detect_lanes(self, image):
        """Detect lane lines using Canny edge detection and Hough transform."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blur, 50, 150)
        
        # Apply ROI mask
        masked_edges = self.region_of_interest(edges)
        
        # Hough line detection
        lines = cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, 
                                minLineLength=100, maxLineGap=50)
        
        return self.process_lines(lines, image.shape)
    
    def process_lines(self, lines, shape):
        """Separate and fit left and right lane lines."""
        if lines is None:
            return self.prev_left_fit, self.prev_right_fit
        
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            if slope < -0.5:
                left_lines.append(line[0])
            elif slope > 0.5:
                right_lines.append(line[0])
        
        left_fit = self.fit_lane(left_lines) if left_lines else self.prev_left_fit
        right_fit = self.fit_lane(right_lines) if right_lines else self.prev_right_fit
        
        self.prev_left_fit = left_fit
        self.prev_right_fit = right_fit
        
        return left_fit, right_fit
    
    def fit_lane(self, lines):
        """Fit polynomial to lane lines."""
        x_coords = []
        y_coords = []
        
        for x1, y1, x2, y2 in lines:
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        return np.polyfit(y_coords, x_coords, 2) if len(x_coords) > 0 else None

class DepthEstimator:
    """Monocular depth estimation using deep learning."""
    
    def __init__(self):
        self.model = self.build_model()
    
    def build_model(self):
        """Build depth estimation network based on ResNet50."""
        base_model = resnet50(pretrained=True)
        
        class DepthNet(nn.Module):
            def __init__(self, encoder):
                super(DepthNet, self).__init__()
                self.encoder = nn.Sequential(*list(encoder.children())[:-2])
                self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(2048, 1024, 3, 2, 1, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(1024, 512, 3, 2, 1, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(512, 256, 3, 2, 1, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(256, 1, 3, 2, 1, 1),
                    nn.Sigmoid()
                )
            
            def forward(self, x):
                features = self.encoder(x)
                depth = self.decoder(features)
                return depth
        
        return DepthNet(base_model)
    
    def estimate_depth(self, image):
        """Estimate depth map from RGB image."""
        # Preprocess image
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        image_tensor = image_tensor / 255.0
        
        # Run inference
        with torch.no_grad():
            depth_map = self.model(image_tensor)
        
        return depth_map.squeeze().numpy()

class PerceptionSystem:
    """Integrated perception system for self-driving vehicles."""
    
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.lane_detector = LaneDetector()
        self.depth_estimator = DepthEstimator()
    
    def process_frame(self, frame):
        """Process single camera frame through all perception modules."""
        # Object detection
        objects = self.object_detector.detect(frame)
        
        # Lane detection
        left_lane, right_lane = self.lane_detector.detect_lanes(frame)
        
        # Depth estimation
        depth_map = self.depth_estimator.estimate_depth(frame)
        
        return {
            'objects': objects,
            'left_lane': left_lane,
            'right_lane': right_lane,
            'depth_map': depth_map
        }
    
    def visualize(self, frame, perception_data):
        """Visualize perception results on frame."""
        output = frame.copy()
        
        # Draw object bounding boxes
        for _, obj in perception_data['objects'].iterrows():
            x1, y1, x2, y2 = int(obj['xmin']), int(obj['ymin']), int(obj['xmax']), int(obj['ymax'])
            label = f"{obj['name']}: {obj['confidence']:.2f}"
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(output, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw lane lines
        if perception_data['left_lane'] is not None:
            self.draw_lane(output, perception_data['left_lane'], (255, 0, 0))
        if perception_data['right_lane'] is not None:
            self.draw_lane(output, perception_data['right_lane'], (0, 0, 255))
        
        return output
    
    def draw_lane(self, image, lane_fit, color):
        """Draw lane line on image."""
        height = image.shape[0]
        y_vals = np.linspace(height // 2, height, 100)
        x_vals = np.polyval(lane_fit, y_vals).astype(int)
        
        points = np.column_stack((x_vals, y_vals.astype(int)))
        cv2.polylines(image, [points], False, color, 3)

if __name__ == "__main__":
    # Example usage
    perception = PerceptionSystem()
    
    # Process video stream
    cap = cv2.VideoCapture('test_video.mp4')
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run perception
        results = perception.process_frame(frame)
        
        # Visualize
        output = perception.visualize(frame, results)
        
        cv2.imshow('Self-Driving Perception', output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
