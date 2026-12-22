function [state, ay] = vehicle_model(delta, stiffness, saturated, car)
% Bicycle model with zero-order-held steering and axle stiffness.
% stiffness columns: front and rear equivalent stiffness in kN/rad.
dt = car.dt;
m = car.m;
Iz = car.Iz;
lf = car.lf;
lr = car.lr;
u = car.u;
limit = [4000 4600];
x = [0; 0];
n = numel(delta);
state = zeros(n,2);
ay = zeros(n,1);
for k = 1:n
    state(k,:) = x';
    angle = delta(k);
    stiffnessN = 1000*stiffness(k,:);
    [k1, ay(k)] = response(x,angle,stiffnessN);
    k2 = response(x+dt*k1/2,angle,stiffnessN);
    k3 = response(x+dt*k2/2,angle,stiffnessN);
    k4 = response(x+dt*k3,angle,stiffnessN);
    x = x+dt*(k1+2*k2+2*k3+k4)/6;
end

    function [dx, acc] = response(z,angle,C)
        slip = [angle-(z(1)+lf*z(2))/u, -(z(1)-lr*z(2))/u];
        force = C.*slip;
        if saturated
            force = limit.*tanh(force./limit);
        end
        acc = sum(force)/m;
        dx = [acc-u*z(2); (lf*force(1)-lr*force(2))/Iz];
    end
end
