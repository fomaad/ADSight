.PHONY: build clean

build:
	cd src && g++ -O3 -march=native -shared -fPIC -o libgeometry_accel.so geometry_accel.cpp

clean:
	rm -f src/libgeometry_accel.so
