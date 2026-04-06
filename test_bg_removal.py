import os
import cv2
import numpy as np
from app.services.bg_removal import remove_background

path='tmp_test_bg.jpg'
img=np.zeros((200,300,3),dtype=np.uint8)
img[:,:]=[0,128,255]
cv2.circle(img,(150,100),60,(0,255,0),-1)
cv2.imwrite(path,img)

out=remove_background(path)
print('output',out,'exists',os.path.exists(out))
