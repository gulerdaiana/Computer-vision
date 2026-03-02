import cv2
import matplotlib.pyplot as plt
import numpy as np
import os


def run_brief_demo(path1, path2):
    # Verificăm dacă fișierele există
    if not os.path.exists(path1) or not os.path.exists(path2):
        print(f"EROARE: Una dintre căi este incorectă:\n1: {path1}\n2: {path2}")
        return

    # Încărcăm imaginile
    img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        print("EROARE: Nu s-au putut incarca imaginile.")
        return

    print("Imagini încărcate. Procesare ORB.")

    # Inițializăm ORB
    orb = cv2.ORB_create(nfeatures=500)

    # Detectăm și calculăm
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    print("Descriptor 1: ",des1[0])
    print("\nDescriptor 2:",des2[0])

    # Potrivire puncte
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    # Desenăm rezultatul
    result_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:25], None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    plt.figure(figsize=(15, 8))
    plt.imshow(result_img)
    plt.axis('off')
    plt.show()


if __name__ == "__main__":

    img_path1 = '/Users/daianaguler/Desktop/Brief/2016-05-15-609b-Eiffel-Tower-Paris-France-800x1200.jpg'
    img_path2 = '/Users/daianaguler/Desktop/Brief/The-Eiffel-Tower-Frances-Global-Icon.jpg'

    run_brief_demo(img_path1, img_path2)