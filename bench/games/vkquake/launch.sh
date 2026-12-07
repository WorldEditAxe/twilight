#!/bin/bash
# launch.sh DEST USER API W H
exec "$1/vkquake" -basedir "$1/data" -nosound -width "$4" -height "$5"
