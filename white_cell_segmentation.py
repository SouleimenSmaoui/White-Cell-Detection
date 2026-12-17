#import opencv
import cv2
from pathlib import Path
#import matplotlib
import matplotlib.pyplot as plt
#import numpy as np
import numpy as np

# Load the bundled example image relative to this script, so it works from any
# current working directory.
IMAGE_PATH = Path(__file__).resolve().with_name('image2.png')
img = cv2.imread(str(IMAGE_PATH))
if img is None:
    raise FileNotFoundError(f'Could not read example image: {IMAGE_PATH}')

#convert image to hsv
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#select only the hue channel
hue_channel = img_hsv[:, :, 0]

#select only the saturation channel
saturation_channel = img_hsv[:, :, 1]

#select only the value channel
value_channel = img_hsv[:, :, 2]

# see the histogram of the grey scale image
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#show the image in grayscale
cv2.imshow('Grayscale Image', img_gray)
#use clahe to normalize the grayscale image
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(11, 11))
img_normalized = clahe.apply(img_gray)
#use otsu's method to find the threshold value
# cv2.threshold returns (threshold value, thresholded image)
otsu_threshold, otsu_mask = cv2.threshold(img_normalized,0,255,cv2.THRESH_BINARY + cv2.THRESH_OTSU,)
otsu_mask_filtered = cv2.medianBlur(otsu_mask, 5)
#show the mask of the otsu's method
cv2.imshow('Otsu Mask', otsu_mask)
#show the image in grayscale
cv2.imshow('Normalized Grayscale Image', img_normalized)
plt.hist(img_normalized.ravel(), bins=256, color='gray', alpha=0.7)
plt.title('Normalized Grayscale Histogram')
plt.xlabel('Pixel Value')
plt.ylabel('Frequency')
plt.show()


#see the histogram of the saturation channel
#plt.hist(saturation_channel.ravel(), bins=256, color='green', alpha=0.7)
#plt.title('Saturation Channel Histogram')
#plt.xlabel('Pixel Value')
#plt.ylabel('Frequency')
#plt.show()

# Use the inverse of the median-filtered Otsu mask as foreground seeds.
segmentation_mask_original = otsu_mask
filled_mask = cv2.bitwise_not(otsu_mask_filtered)
component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
    filled_mask, connectivity=8
)
segmentation_mask = np.zeros_like(filled_mask)
minimum_seed_area = 400
for component_id in range(1, component_count):
    area = component_stats[component_id, cv2.CC_STAT_AREA]
    if area < minimum_seed_area:
        continue
    x = component_stats[component_id, cv2.CC_STAT_LEFT]
    y = component_stats[component_id, cv2.CC_STAT_TOP]
    w = component_stats[component_id, cv2.CC_STAT_WIDTH]
    h = component_stats[component_id, cv2.CC_STAT_HEIGHT]
    pad = max(12, int(0.35 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    seed = (component_labels[y0:y1, x0:x1] == component_id).astype(np.uint8) * 255
    roi = img[y0:y1, x0:x1].copy()
    kernel_size = max(9, int(0.8 * max(w, h)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (kernel_size, kernel_size))
    search_area = cv2.dilate(seed, kernel, iterations=1) > 0
    markers = np.ones(seed.shape, dtype=np.int32)
    markers[search_area] = 0
    sure_foreground = cv2.erode(
        seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    ) > 0
    if not np.any(sure_foreground):
        sure_foreground = seed > 0
    markers[sure_foreground] = 2
    cv2.watershed(roi, markers)
    segmented = np.where(markers == 2, 255, 0).astype(np.uint8)
    segmentation_mask[y0:y1, x0:x1] = cv2.bitwise_or(
        segmentation_mask[y0:y1, x0:x1], segmented
    )

object_contours, _ = cv2.findContours(
    segmentation_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)
print(f'Otsu threshold: {otsu_threshold:.1f}')
print(f'Watershed objects: {len(object_contours)}')

# Keep saturation statistics for the existing color-feature selection step.
histogram = cv2.calcHist([saturation_channel], [0], None, [256], [0, 256]).ravel()
peak_value = int(np.argmax(histogram))

###############################
'''Select the white cells '''
###############################
#select the lower and upper bounds of the second peak value in the saturation channel
tolerance = 20
search_hist = histogram.copy()
search_hist[max(0, peak_value - tolerance):min(256, peak_value + tolerance + 1)] = 0

second_peak = int(np.argmax(search_hist))
first_lower = max(0, peak_value - tolerance)
first_upper = min(255, peak_value + tolerance)
second_lower = max(0, second_peak - tolerance)
second_upper = min(255, second_peak + tolerance)

# Plot the histogram, both peak positions, and their tolerance ranges
pixel_values = np.arange(256)
plt.plot(pixel_values, histogram, label='Saturation-channel histogram')
plt.axvspan(first_lower, first_upper, color='tab:orange', alpha=0.2,
            label=f'First peak range: {first_lower}-{first_upper}')
plt.axvline(peak_value, color='tab:orange', linestyle='--',
            label=f'First peak: {peak_value}')
plt.axvspan(second_lower, second_upper, color='tab:green', alpha=0.2,
            label=f'Second peak range: {second_lower}-{second_upper}')
plt.axvline(second_peak, color='tab:green', linestyle='--',
            label=f'Second peak: {second_peak}')
plt.xlabel('Saturation Value')
plt.ylabel('Frequency')
plt.title('Saturation Histogram with Peak Tolerance Ranges')
plt.xlim(0, 255)
plt.legend()
plt.tight_layout()
plt.show()
binary_image = cv2.inRange(saturation_channel,second_upper,255)

#Fuzzy logic to determine if the object is a high-potential white cell based on the fraction of white pixels, saturation, and value

# Adjust the criterion weights and cutoff here.
criterion_weights = {
    'white_pixel_fraction': 30,
    'saturation': 60,
    'value': 10,
}
high_potential_cutoff = 45
total_weight = sum(criterion_weights.values())
if total_weight <= 0 or any(weight < 0 for weight in criterion_weights.values()):
    raise ValueError('Criterion weights must be non-negative and have a positive sum.')

result_image = img.copy()
high_potential_objects = 0
for contour in object_contours:
    x, y, w, h = cv2.boundingRect(contour)
    local_contour = contour.copy()
    local_contour[:, :, 0] -= x
    local_contour[:, :, 1] -= y

    object_region = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(object_region, [local_contour], -1, 255, cv2.FILLED)
    object_area = int(np.count_nonzero(object_region))
    if object_area == 0:
        continue

    mask_roi = binary_image[y:y + h, x:x + w]
    white_pixels = (mask_roi > 0) & (object_region > 0)
    white_pixel_count = int(np.count_nonzero(white_pixels))
    white_pixel_fraction = white_pixel_count / object_area

    if white_pixel_count:
        saturation_roi = saturation_channel[y:y + h, x:x + w]
        value_roi = value_channel[y:y + h, x:x + w]
        saturation_membership = float(np.mean(saturation_roi[white_pixels])) / 255
        value_membership = float(np.mean(value_roi[white_pixels])) / 255
    else:
        saturation_membership = 0.0
        value_membership = 0.0

    likelihood = 100 * (
        criterion_weights['white_pixel_fraction'] * white_pixel_fraction
        + criterion_weights['saturation'] * saturation_membership
        + criterion_weights['value'] * value_membership
    ) / total_weight

    if likelihood >= high_potential_cutoff:
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
        label = f'{likelihood:.1f}%'
        label_y = max(y - 10, 20)
        cv2.putText(
            result_image, label, (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA
        )
        high_potential_objects += 1

print(f'Number of white cells identified: {high_potential_objects}')

###############################
'''PLOT'''
###############################
#show the hue, saturation and value channels with reducing size to 50%
hue_channel_resized = cv2.resize(hue_channel, (0, 0), fx=0.5, fy=0.5)
value_channel_resized = cv2.resize(value_channel, (0, 0), fx=0.5, fy=0.5)
saturation_channel_resized = cv2.resize(saturation_channel, (0, 0), fx=0.5, fy=0.5)
binary_image_resized = cv2.resize(binary_image, (0, 0), fx=0.5, fy=0.5)
segmentation_mask_original_resized = cv2.resize(segmentation_mask_original, (0, 0), fx=0.5, fy=0.5)
##segmentation_mask_eroded_resized = cv2.resize(segmentation_mask_eroded, (0, 0), fx=0.5, fy=0.5)
segmentation_mask = cv2.resize(segmentation_mask, (0, 0), fx=0.5, fy=0.5)
filled_mask_resized = cv2.resize(filled_mask, (0, 0), fx=0.5, fy=0.5)
result_image_resized = cv2.resize(result_image, (0, 0), fx=0.5, fy=0.5)
cv2.imshow('Hue Channel', hue_channel_resized)
cv2.imshow('Value Channel', value_channel_resized)
cv2.imshow('Saturation Channel', saturation_channel_resized)
cv2.imshow('Binary Image', binary_image_resized)
cv2.imshow('Segmentation Mask Original', segmentation_mask_original_resized)
##cv2.imshow('Segmentation Mask Eroded', segmentation_mask_eroded_resized)
cv2.imshow('Segmentation Mask', segmentation_mask)
cv2.imshow('Median-filtered Otsu foreground seeds', filled_mask_resized)
cv2.putText(result_image_resized, f'Number of white cells identified: {high_potential_objects}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
cv2.imshow('High-potential white cells', result_image_resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
