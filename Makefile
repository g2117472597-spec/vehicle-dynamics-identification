.PHONY: all pdf package
REPORT = 车辆动力学模型辨识-课程提交版.pdf
PACKAGE = 车辆动力学模型辨识-MATLAB复现包.zip
TEX = xelatex -interaction=nonstopmode -halt-on-error -output-directory=../build main.tex

all: pdf package

pdf:
	mkdir -p build 提交文件
	cd report && $(TEX)
	cd report && $(TEX)
	cp build/main.pdf "提交文件/$(REPORT)"

package:
	mkdir -p build 提交文件
	cd matlab && zip -q -X -FS "../build/$(PACKAGE)" run_vehicle_identification.m vehicle_model.m vehicle_rls.m vehicle_noise.mat reference_results/*.csv
	cp "build/$(PACKAGE)" "提交文件/$(PACKAGE)"
