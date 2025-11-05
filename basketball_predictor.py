import cv2 
import cvzone
import numpy as np
from cvzone.ColorModule import ColorFinder
import math

cap = cv2.VideoCapture('Videos/vid (4).mp4')


#colour finder object
myColourFinder=ColorFinder(False)
hsvVals = {'hmin': 8, 'smin': 124, 'vmin': 13, 'hmax': 24, 'smax': 255, 'vmax': 255}
# hsvVals= 'red'

#variables
posListX, posListY=[],[]
xList=[item for item in range (0,1300)]
prediction= False


while True:
    #Grab the image 
    success,img= cap.read()
    # img=cv2.imread("Ball.png")
    img=img[0:900, :]


    #colour of ball
    imgColor, mask= myColourFinder.update(img, hsvVals)

    #Location of ball
    imgContours, contours = cvzone.findContours(img, mask,minArea=200)
    # perimeter = cv2.arcLength(contours, True)
    # area = cv2.contourArea(contours)
    # circularity = 4 * np.pi * (area / (perimeter * perimeter))
    # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # edges = cv2.Canny(blurred, 50, 150)
    # contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ball_contour = None
    # for contour in contours:
    #     if circularity > 0.7 and cv2.contourArea(contour) > 200:
    #         ball_contour = contour
    #         break

    if contours:
        posListX.append(contours[0]['center'][0])    
        posListY.append(contours[0]['center'][1])    
        # print(cx,cy)
        # cv2.circle(imgContours,(cx,cy),5,(0,255,0), cv2.FILLED)
    if posListX:
        #Polynomial regression y=Ax^2+Bx+C    
        A,B,C=np.polyfit(posListX,posListY,2) 




        for i, (posx,posY) in enumerate(zip(posListX, posListY)):
            pos=(posx,posY)
            cv2.circle(imgContours, pos,10,(0,255,0),cv2.FILLED)
            if i ==0:
                cv2.line(imgContours, pos, pos,(0,255,0),2)
            else:
                cv2.line(imgContours, pos, (posListX[i-1],posListY[i-1]),(0,255,0),2)

        


        for x in xList:
            y=int( A*x**2 + B*x + C)
            cv2.circle(imgContours, (x,y),5,(255,0,255),cv2.FILLED)

        if len(posListX)<10:
            

            #prediction 
            #x values 330 to 430 Y 590 
            a=A
            b=B
            c = C - 590
            x= int((-b - math.sqrt(b**2-(4*a*c)))/(2*a))
            prediction= 330<x<430
            print(x)
        if prediction:
            # print("Basketball")
            cvzone.putTextRect(imgContours, "Basket",(50,150), scale=5, thickness=5,
                               colorR=(0,200,0), offset=20)
        else:
            print("no basketball")
            cvzone.putTextRect(imgContours, "No Basket",(50,150), scale=5, thickness=5,
                               colorR=(0,0,200), offset=20)

    #Display 
    imgContours=cv2.resize(imgContours, (0,0), None,0.7,0.5)
    # cv2.imshow("Image",img)
    cv2.imshow("ImageColour",imgContours)
    if cv2.waitKey(100) & 0xFF == ord('q'):
            break
    
