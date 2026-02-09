import cv2 as cv
import numpy as np


class Tracker:

    cam = 0
    ret = False
    unModifiedFrame = 0
    frame = 0
    circleList = []
    lineList = []
    idList = []

    def __init__(self):
        print("successful")
        self.cam = cv.VideoCapture(0)
        if not self.cam.isOpened():
            print("Cannot open camera")
            exit()
    
    def captureFrame(self):
        self.ret, self.frame = self.cam.read()
        self.unModifiedFrame = self.frame
        self.circleList = []
        self.lineList = []
        if not self.ret:
            print("Can't receive frame (stream end?). Exiting ...")
            exit()

    def getFrame(self):
        return self.unModifiedFrame
        

    def close(self):
        self.cam.release()
        cv.destroyAllWindows()

    def getCircles(self, maxRadius, minRadius):
        img = cv.medianBlur(self.frame,5)
        
        img = img[:,:,0]

        self.frame = cv.cvtColor(img,cv.COLOR_GRAY2BGR)
        
        circles = cv.HoughCircles(img,cv.HOUGH_GRADIENT,1,30,param1=50,param2=40,minRadius=minRadius,maxRadius=maxRadius)
        try:
            circles = np.uint16(np.around(circles))
            for i in circles[0,:]:
                # draw the outer circle
                cv.circle(self.unModifiedFrame,(i[0],i[1]),i[2],(0,255,0),2)
                # draw the center of the circle
                cv.circle(self.unModifiedFrame,(i[0],i[1]),2,(0,0,255),3)
                text = "[" + i[0] + ", " + i[1] + "]"
                cv.putText(self.unModifiedFrame, text, (i[0] + 5,i[1]), cv.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                self.circleList.append((i[0],i[1],i[2]))
        except TypeError:
            print("no circles found")
            return

    def getRet(self):
        return self.ret
    
    def getLines(self, minLength, maxGap):
        img = self.unModifiedFrame
        img = cv.medianBlur(img, 5)
        gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray,50,150,apertureSize = 3)
        try:
            lines = cv.HoughLinesP(edges,1,np.pi/180,120,minLineLength=minLength,maxLineGap=maxGap)
            for line in lines:
                x1,y1,x2,y2 = line[0]
                self.lineList.append((x1,y1,x2,y2))
            self.mergeLines(10)
            for line in self.lineList:
                cv.line(self.unModifiedFrame,(line[0],line[1]),(line[2],line[3]),(0,255,0),2)
        except TypeError:
            print("no lines found")
            return
        
    def mergeLines(self, threshold):
        for line in self.lineList:
            for line2 in self.lineList:
                if (line == line2):
                    continue
                slope1 = (line[1] - line[3]) / (line[0] - line[2])
                slope2 = (line2[1] - line2[3]) / (line2[0] - line2[2])
                intercept1 = line[0] * (-1) * slope1 + line[1]
                intercept2 = line2[0] * (-1) * slope2 + line2[1]
                if (abs(intercept1 - intercept2) < threshold):
                    xList = [line[0],line[2],line2[0],line2[2]]
                    xList.sort()
                    lowx = 0
                    lowy = 0
                    highx = 0
                    highy = 0
                    if (xList[0] == line[0]):
                        lowx = line[0]
                        lowy = line[1]
                    elif (xList[0] == line[2]):
                        lowx = line[2]
                        lowy = line[3]
                    elif (xList[0] == line2[0]):
                        lowx = line2[0]
                        lowy = line2[1]
                    elif (xList[0] == line2[2]):
                        lowx = line2[2]
                        lowy = line2[3]
                    if (xList[3] == line[0]):
                        highx = line[0]
                        highy = line[1]
                    elif (xList[3] == line[2]):
                        highx = line[2]
                        highy = line[3]
                    elif (xList[3] == line2[0]):
                        highx = line2[0]
                        highy = line2[1]
                    elif (xList[3] == line2[2]):
                        highx = line2[2]
                        highy = line2[3]
                    
                    self.lineList.remove(line)
                    self.lineList.remove(line2)
                    self.lineList.append([lowx, lowy, highx, highy])
                    self.mergeLines(self,threshold)
    
    
    def findParallel(self, athreshold, dthreshold):
        for line1 in self.lineList:
            for line2 in self.lineList:
                if (line1 == line2):
                    continue
                theta1 = np.atan2((line1[3]-line1[1]),(line1[2]-line1[0]))
                theta2 = np.atan2((line2[3]-line2[1]),(line2[2]-line2[0]))
                if (abs(theta1 - theta2) < athreshold):
                    distance = np.sqrt((line1[1]-line2[1])^2 + (line1[0]-line2[0])^2)
                    if (distance < dthreshold):
                        midX = float((line1[0] + line1[2] + line2[0] + line2[2])) / 4
                        midY = float((line1[1] + line1[3] + line2[1] + line2[3])) / 4
                        cv.circle(self.unModifiedFrame,(int(midX),int(midY)),2,(255,255,0),3)

    def maskHSV(self, lowHSV, highHSV):
        hsv = cv.cvtColor(self.unModifiedFrame, cv.COLOR_BGR2HSV)

        mask = cv.inRange(hsv, lowHSV, highHSV)
        mask = self.clean_and_isolate_largest(mask)

        center = self.findCenter(mask)

        confidence = self.detect_object_pose(mask);


        

        self.frame = cv.bitwise_and(self.unModifiedFrame,self.unModifiedFrame, mask= mask)
        self.unModifiedFrame = cv.circle(self.unModifiedFrame,center,2,(255,255,0),3)
        self.unModifiedFrame = cv.putText(self.unModifiedFrame, ("angle: " + str(confidence["angle"]) + " confidence: " + str(confidence["confidence"])), confidence["center"], 1, 2.0, (255,255,0),1)

    def findPendulum(self, threshold):
        
        return
    
    def findCenter(self, mask):

        # Compute image moments
        M = cv.moments(mask)

        if M["m00"] == 0:
            # No foreground pixels
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy)
    
    def findAngle(self, mask):

        # Find contours
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return None

        # Take largest contour (your object)
        cnt = max(contours, key=cv.contourArea)

        # Minimum area rectangle
        rect = cv.minAreaRect(cnt)
        ((cx, cy), (w, h), angle) = rect

        # OpenCV angle quirks:
        # angle is in range [-90, 0)
        # Adjust so angle follows long axis

        if w < h:
            angle = angle + 90

        # Convert to 0–180 range
        if angle < 0:
            angle += 180

        return angle
    
    def cleanMask(self, mask):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5,5))

        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

        return mask
    
    def clean_and_isolate_largest(self,mask):

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5,5))

        # Remove speckles
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Keep only largest contour
        largest = max(contours, key=cv.contourArea)

        isolated = np.zeros_like(mask)
        cv.drawContours(isolated, [largest], -1, 255, -1)

        return isolated
    
    def detect_object_pose(self,mask,expected_aspect=5.0,expected_area=None):

        isolated = self.clean_and_isolate_largest(mask)

        if isolated is None:
            return None

        contours, _ = cv.findContours(isolated, cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)

        cnt = contours[0]
        area = cv.contourArea(cnt)

        rect = cv.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect

        if w == 0 or h == 0:
            return None

        aspect = max(w,h) / min(w,h)

        # Fix OpenCV angle
        if w < h:
            angle += 90
        if angle < 0:
            angle += 180

        # Solidity
        hull = cv.convexHull(cnt)
        hull_area = cv.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # ---- Confidence terms ----

        # Aspect score (perfect = 1)
        aspect_score = max(0, 1 - abs(aspect - expected_aspect) / expected_aspect)

        # Solidity score
        solidity_score = np.clip(solidity, 0, 1)

        # Area score (optional calibration)
        if expected_area:
            area_score = max(0, 1 - abs(area - expected_area) / expected_area)
        else:
            area_score = 1.0

        # Weighted confidence
        confidence = (
            0.4 * aspect_score +
            0.4 * solidity_score +
            0.2 * area_score
        )

        return {
            "center": (int(cx), int(cy)),
            "angle": angle,
            "confidence": float(np.clip(confidence, 0, 1)),
            "area": area,
            "aspect": aspect,
            "solidity": solidity
        }



    
        
    
def main():
    track = Tracker()

    while True:
        # Capture frame-by-frame
        track.captureFrame()
    
        # if frame is read correctly ret is True
        if not track.getRet():
            print("Can't receive frame (stream end?). Exiting ...")
            break
        # Our operations on the frame come here
        track.maskHSV((110,20,20),(130,255,255))

        track.maskHSV((0,20,20),(5,255,255))
        

        # Display the resulting frame
        cv.imshow('frame', track.getFrame())
        if cv.waitKey(1) == ord('q'):
            break
    track.close()
main()
