
import cv2


region_list = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print( 'X:',x, ',  Y', y)
        region_list.append([x, y])
        font = cv2.FONT_HERSHEY_SIMPLEX
        strXY = str(x) + " " + str(y)
        cv2.putText(frame, strXY, (x, y), font, .5, (255, 255, 0), 2)
        points.append((x, y))
        if len(points) >= 2:
            cv2.line(frame, points[-1], points[-2], (255, 0, 0), 2)
        cv2.imshow('image', frame)

    if event == cv2.EVENT_RBUTTONDOWN:
        blue = frame[y, x, 0]
        green = frame[y, x, 1]
        red = frame[y, x, 2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        strBGR = str(blue) + " " + str(green) + " " + str(red)
        cv2.putText(frame, strBGR, (x, y), font, .5, (0, 255, 255), 2)
        cv2.imshow('image', frame)


video_path1 = r"rtsp://admin:pass@123@117.254.110.186:1059/14/2"
cap = cv2.VideoCapture(video_path1)
cv2.namedWindow("image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("image", 1000, 700)


# ret, frame = cap.read()
# if not ret:
#     print("End of video or error reading frame.")
frame = None
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video or error reading frame.")
        continue

    cv2.imshow("image", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cv2.imshow("image", frame)
points = []

cv2.setMouseCallback('image', click_event)


cv2.waitKey(0)
cv2.destroyAllWindows()

print(region_list)


