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

        self.unModifiedFrame = cv.bitwise_and(self.unModifiedFrame,self.unModifiedFrame, mask= mask)

    def findPendulum(self, threshold):
        return


    
        
    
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
        track.maskHSV((1,1,1),(255,255,255))
        track.getCircles(100,0)
        track.getLines(20, 10)
        track.findParallel(20,20)
        # Display the resulting frame
        cv.imshow('frame', track.getFrame())
        if cv.waitKey(1) == ord('q'):
            break
    track.close()
main()