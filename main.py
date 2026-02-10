import cv2 as cv
import numpy as np



#main tracker class, usage is as follows:
# 1: create an instance of Tracker
# for each frame:
# 1: Tracker.captureFrame() ; updates the unModifiedFrame and frame in Tracker
# 2: check Tracker.getRet() ; make sure the frameCapture() was successful, if ret is true then the capture was successful
# 3: use various pipeline functions, all of them automatically add the data to the unModifiedFrame, the functions are:
# getCircles(maxRadius,minRadius) ; marks all circles found in the current frame and adds them to circleList
# findLines(minLength,maxGap) ; marks all lines found in the current frame and adds them to lineList
# maskAndFindHSV(self, minHSV, maxHSV) ; finds the largest object and angle of the object for a HSV range
# 4: cv.imshow('(window name', Tracker.getFrame()) or Tracker.getPendulum() to get data

class Tracker:

    cam = 0 # camera instance
    ret = False # a boolean to check if camera is started
    unModifiedFrame = 0 # the frame without modifications
    frame = 0 # the frame with all data drawn on it from pipeline functions
    currentPendulumPos = [0.0,0.0,0.0,0.0] #the current pendulum position: {(int) x, (int) y, (float) angle, (float) confidence}
    circleList = []; # list of the circles found in the current frame, updated by findCircles(self, maxRadius, minRadius)
    lineList = []; # list of lines found in the current frame, updated by findLines(self, minLength, maxGap)

    # initialization of cam and ret
    def __init__(self):
        print("successful")
        self.cam = cv.VideoCapture(0)
        if not self.cam.isOpened():
            print("Cannot open camera")
            exit()

    #frame capture function, updates frame and unModifiedFrame
    def captureFrame(self):
        self.ret, self.frame = self.cam.read()
        self.unModifiedFrame = self.frame
        self.circleList = []
        self.lineList = []
        if not self.ret:
            print("Can't receive frame (stream end?). Exiting ...")
            exit()

    #returns the frame variable
    def getFrame(self):
        return self.frame

    #closes the instance of cam, used at the end of the program     
    def close(self):
        self.cam.release()
        cv.destroyAllWindows()

    #returns ret variable
    def getRet(self):
        return self.ret
    
    #returns circles detected with a maximum radius and minimum radius
    def getCircles(self, maxRadius, minRadius):
        img = cv.medianBlur(self.unModifiedFrame,5)
        
        img = img[:,:,0]
        
        circles = cv.HoughCircles(img,cv.HOUGH_GRADIENT,1,30,param1=50,param2=40,minRadius=minRadius,maxRadius=maxRadius)
        try:
            circles = np.uint16(np.around(circles))
            for i in circles[0,:]:
                # draw the outer circle
                cv.circle(self.frame,(i[0],i[1]),i[2],(0,255,0),2)
                # draw the center of the circle
                cv.circle(self.frame,(i[0],i[1]),2,(0,0,255),3)
                text = "[" + i[0] + ", " + i[1] + "]"
                cv.putText(self.frame, text, (i[0] + 5,i[1]), cv.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                self.circleList.append((i[0],i[1],i[2]))
        except TypeError:
            print("no circles found")
            return

    #returns lines detected with a minimum length and a maximum gap 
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
            for line in self.lineList:
                cv.line(self.frame,(line[0],line[1]),(line[2],line[3]),(0,255,0),2)
        except TypeError:
            print("no lines found")
            return

    # uses a lowHSV value and highHSV value to mask the unModifiedFrame, 
    # eliminate noise, and find the center and angle of the pendulum
    def maskAndFindHSV(self, lowHSV, highHSV):
        hsv = cv.cvtColor(self.unModifiedFrame, cv.COLOR_BGR2HSV)

        mask = cv.inRange(hsv, lowHSV, highHSV)
        mask = self.cleanIsolateLargest(mask)

        center = self.findCenter(mask)

        confidence = self.detectPos(mask);

        try:
            if (confidence["confidence"] > 0.7):
            

                self.frame = cv.circle(self.frame,center,2,(255,255,0),3)
                self.frame = cv.putText(self.frame, ("angle: " + str(confidence["angle"]) + " confidence: " + str(confidence["confidence"])), confidence["center"], 1, 2.0, (255,255,0),1)
            else:
                self.currentPendulumPos = [0.0, 0.0, 0.0, 0.0]
        except TypeError:
                print("error3")
    
    #returns the pendulums position, angle, and a confidence score as [x,y,theta,confidence]
    def getPendulum(self):
        return self.currentPendulumPos
    
    #uses the inputted mask to find the center of the masked object returns a tuple int (x,y)
    def findCenter(self, mask):

        # Compute image moments
        M = cv.moments(mask)

        if M["m00"] == 0:
            # No foreground pixels
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy)
    
    #uses the inputted mask to find the approximate angle of the masked object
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

    #cleans and isloates the inputted mask, removes small objects, noise, and isolates the largest masked object, 
    #returns the mask after cleaning and isolating
    def cleanIsolateLargest(self,mask):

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

    #detects the position of the pendulum, returns a dictionary with:
    # "center": int (x,y) 
    # "angle": float theta
    # "confidence": float confidence
    # "area": float area
    # "aspect": apectRatio
    # "solidity": solidity
    def detectPos(self,mask,expected_aspect=5.0,expected_area=None):
        try:
            isolated = self.cleanIsolateLargest(mask)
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

            self.currentPendulumPos[0] = cx
            self.currentPendulumPos[1] = cy
            self.currentPendulumPos[2] = angle
            self.currentPendulumPos[3] = float(np.clip(confidence, 0, 1))

            return {
                "center": (int(cx), int(cy)),
                "angle": angle,
                "confidence": float(np.clip(confidence, 0, 1)),
                "area": area,
                "aspect": aspect,
                "solidity": solidity
            }
        except cv.error:
            print("error2")



    
        
    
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
        track.maskAndFindHSV((110,20,20),(130,255,255))
        

        # Display the resulting frame
        cv.imshow('frame', track.getFrame())
        if cv.waitKey(1) == ord('q'):
            break
    track.close()
main()
