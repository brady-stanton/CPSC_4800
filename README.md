# CPSC_4800
Work for CPSC 4800: Computer Vision final project.

annotate.py: opens videos from videos folder, uses keyboard keys to label segments of the video as tuck, pike, straight, twisting, or other. Saves the series of frames labeled as a position to annotations.csv.

extract.py: uses annotations.csv file alongside videos in videos folder to separate individual frames of video and place into respective position subfolders within dataset folder.

annotate.py usage: 
 * space bar: toggles pause/play
 * a: previous frame
 * d: next frame
 * f: back 1 second
 * h: fwd 1 second
 * j: back 3 seconds
 * l: fwd 3 seconds
 * s: set start point for labeling section of video (also pauses if playing)
 * w: label section as twisting
 * t: label section as tuck
 * i: label section as straight
 * o: label section as "other"
 * p: label section as pike

After using annotate.py via "python annotate.py videos/{video_name}", use extract.py via "python extract.py".

Then, open the dataset folder in your file explorer. Scroll through each frame to ensure that every image is placed in the proper folder. For tuck, pike, twisting, and straight, this is fairly straightforward. For "other," label starts and transitions in dives that don't fit neatly into other sections. This may not have as much data, but as long as the model has some category to place images that aren't one of the other options into, it is good.

Use roi.py on a photo from each practice session recorded and use the mouse to mark where the region that divers might be in the air is. Take these coordinates and add to the set in crop.py, alongside the video name, so that each video gets cropped to that region. Run crop.py to create the dataset_cropped files which will be given to the model for training.

I may add another cropping step which uses YOLO to detect humans and crop further to the diver themself midair for each image. Before this, I will test without to see if I can get a decent accuracy without this.

Without any YOLO detection and just my manual cropping, train simply with "python training.py". Then, you can run "python classify.py {image_path}" to test on any image of your choosing.

With the current state, it seems to work fairly well for tuck, pike, and straight images which are of a decent resolution and have a distinct separation between the diver and the background. On uneven backgrounds and blurry or pixelated images, the model is less effective. Sometimes, it is very confidently incorrect. It seems to have a particularly hard time with twisters. This is fair, since one of the only distinguishing features between straight and twisting is the arm position, but it often thinks a twisting position is tuck or pike, with fairly high confidence, while leaving twisting as low as 0.01% in the case of "ryan_twist". Then, there are some that essentially baffle me - it is 85% certain that the "tyler_tuck" image, which is a pretty clear tuck, is a pike. Clearly, there are issues, but the root cause is harder to pinpoint.