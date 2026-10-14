function [F1,F2]=ConsolidateForce(DSIF_Forces,XYZ1,XYZ2)

        XYZ1Base=DSIF_Forces(:,1:3);
        F1=DSIF_Forces(:,4:6);
        XYZ2Base=DSIF_Forces(:,7:9);
        F2=DSIF_Forces(:,10:12);

        ll=length(XYZ1);
        tt=length(XYZ1Base);

        FMag=zeros(ll,3);
        Checked1=false(ll,1);
        FMag2=zeros(ll,3);
        Checked2=false(ll,1);
        hh=waitbar(0,'Processing...');
        for i=1:length(XYZ1Base)
                Assigned1=false;
                Assigned2=false;
                Rcor=XYZ1Base(i,:)-XYZ1;                        %Radius of All Points
                Rval=sqrt(sum(Rcor.^2,2));                  %Distance R between selected point and all points
                [~,I]=sort(Rval);

                Rcor=XYZ2Base(i,:)-XYZ2;                        %Radius of All Points
                Rval=sqrt(sum(Rcor.^2,2));                  %Distance R between selected point and all points
                [~,I2]=sort(Rval);
                
                while ~Assigned1

                        if ~Checked1(I(1))
                        
                            FMag(I(1),:)=F1(i,:);
                            Checked1(I(1))=true;
                            Assigned1=true;
        
                        else
        
                            I=I(2:end);
        
                        end

                end

                while ~Assigned2

                        if ~Checked2(I2(1))
                        
                            FMag2(I2(1),:)=F2(i,:);
                            Checked2(I2(1))=true;
                            Assigned2=true;
        
                        else
        
                            I2=I2(2:end);
        
                        end

                end
            waitbar(i/tt, hh, sprintf('Progress of Force Consolidation: %.2f%%', (i/tt)*100));
        end
        
        close(hh)
        F1=FMag;
        F2=FMag2;

end