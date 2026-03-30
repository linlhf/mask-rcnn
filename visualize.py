import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
def random_colour_masks(mask,idx):
    colours = [[0, 255, 0],[0, 0, 255],[255, 0, 0],[0, 255, 255],[255, 255, 0],
               [255, 0, 255],[80, 70, 180],[250, 80, 190],[245, 145, 50],
               [70, 150, 250],[50, 190, 190]]
    r = np.zeros_like(mask).astype(np.uint8)
    g = np.zeros_like(mask).astype(np.uint8)
    b = np.zeros_like(mask).astype(np.uint8)
    r[mask == 1], g[mask == 1], b[mask == 1] = colours[idx%len(colours)]
    coloured_mask = np.stack([r, g, b], axis=2)
    return coloured_mask

def visualize_results(image, results, id, epoch):        
    boxes = results['boxes']
    labels = results['labels']
    scores = results['scores']
    masks = results['masks']

    # convert tensor image to numpy array
    image = image.permute(1, 2, 0).numpy()

    # copy to draw on
    image_copy = (np.copy(image)*255).astype(np.uint8)

    # visualize the detections
    for i in range(len(boxes)):
        box = boxes[i].tolist()
        label = labels[i].item()
        score = scores[i].item()
        mask = masks[i, 0].numpy()

        # get rgb mask
        mask = (mask > 0.5)
        rgb_mask = random_colour_masks(mask,i)
        # draw the mask on the image
        image_copy = cv2.addWeighted(image_copy, 1.0, rgb_mask, 0.5, 0)
        # draw the box and label
        if score > 0.8:  # green for correct predictions (high score)
            color = (0, 255, 0)
        else:  # red for bad predictions (low score)
            color = (255, 0, 0)
        cv2.rectangle(image_copy, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)

        # print the score on the image
        label_text = f"{label}: {score:.2f}"
        cv2.putText(image_copy, label_text, (int(box[0]), int(box[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # 显示图像
    plt.imshow(image_copy)
    plt.axis('off')
    if not os.path.exists('output'):
        os.mkdir('output')
    if not os.path.exists(f'output/epoch_{epoch}'):
        os.mkdir(f'output/epoch_{epoch}')
    plt.savefig(f'output/epoch_{epoch}/result_{id}.png', bbox_inches='tight', pad_inches=0.0)