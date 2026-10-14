function idx=Index_Formed_Points(DSIFXYZ,XYZ,outter)


[DensConv,~,idx]=find_edge_points(DSIFXYZ);

for i=1:outter

polyedge=DensConv(idx==i,:);

 [in,on] = inpolygon(XYZ(:,1), XYZ(:,2), polyedge(:,1), polyedge(:,2));

          inon=in|on;
          if i>1
            inon=~inon;
            POI=POI&inon;
          else
              POI=inon;
          end
          
end

idx=double(POI);


end