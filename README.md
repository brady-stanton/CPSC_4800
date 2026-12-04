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