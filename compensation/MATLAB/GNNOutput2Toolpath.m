clear all
clear all
%close all

Partnames=["GOGG","CONE","Pyramid","FUNN","ABOWL","OVAL"];
foldernames=["1","2","3","4","5","1"];

j=1;

    partname=Partnames(j);
    foldername=foldernames(j);

i=5;

numb=num2str(i);

filename=[partname+numb];
load("C:\Users\brett\Desktop\Northwestern\Research\ML Machina Labs\NU Data Aquistition Round "+foldername+"\MATLABDATA\"+filename+"F.mat")

idx=logical(idx);

XYZ1crop = XYZ1(idx,:);

% Step 2: Map old indices -> new indices
old2new = zeros(size(idx));
old2new(idx) = 1:nnz(idx);

% Step 3: Keep triangles where all 3 vertices are "true"
keepTri = all(idx(Triangular2), 2);
Tricrop = Triangular2(keepTri,:);

% Step 4: Remap triangle indices to reduced XYZ
Tricrop = old2new(Tricrop);


[Slicepts]=SliceZDirection(XYZ1crop,Tricrop);
