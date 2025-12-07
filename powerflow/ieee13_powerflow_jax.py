import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
import os#, sys, time
import copy
import importlib.resources
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import jax
import jax.numpy as jnp


class Network_3ph:
    def __init__(self):
        #Default constructor, which sets up the IEEE 13 bus network
        self.Vslack = 4.16e3 #slack bus line-to-line voltage
        self.Vslack_ph = self.Vslack/np.sqrt(3) #slack bus phase voltage
        self.N_iter = 30 #Z bus power flow iterations
        self.setup_network_ieee13() #by default set up the IEEE 13 bus network
        self.update_YandZ() #setup the Z and Y bus matricies

    def update_YandZ(self):
        """
        Update the network admittance and impedance matrices

        """        
        #Set the Y bus matrix
        self.N_buses = len(self.bus_df) # update number of buses/lines
        self.N_lines = len(self.line_df)
        self.N_transformers = len(self.transformer_df)
        self.N_capacitors = len(self.capacitor_df)
        
        self.Ynet = np.zeros([(self.N_buses)*3,(self.N_buses)*3],
                              dtype=np.complex128)
        self.list_Yseries = []
        self.list_Yshunt = []
        for line_ij in range(self.N_lines):
            Zaa = self.line_df.iloc[line_ij]['Zaa']
            Zbb = self.line_df.iloc[line_ij]['Zbb']
            Zcc = self.line_df.iloc[line_ij]['Zcc']
            Zab = self.line_df.iloc[line_ij]['Zab']
            Zac = self.line_df.iloc[line_ij]['Zac']
            Zbc = self.line_df.iloc[line_ij]['Zbc']
            Baa = self.line_df.iloc[line_ij]['Baa']
            Bbb = self.line_df.iloc[line_ij]['Bbb']
            Bcc = self.line_df.iloc[line_ij]['Bcc']
            Bab = self.line_df.iloc[line_ij]['Bab']
            Bac = self.line_df.iloc[line_ij]['Bac']
            Bbc = self.line_df.iloc[line_ij]['Bbc']
            Zseries = np.array([[Zaa,Zab,Zac],[Zab,Zbb,Zbc],[Zac,Zbc,Zcc]])
            phases = [Zaa!=0,Zbb!=0,Zcc!=0]
            phases_reduced_indexes = [0,int(Zaa!=0),int(Zaa!=0)+int(Zbb!=0)]

            #i.e. for reduced Y, phase indexes depend on which are present
            Zseries_reduced = Zseries[phases,:][:,phases]
            Yseries_reduced = np.linalg.inv(Zseries_reduced)
            Yseries = np.zeros([3,3],dtype=np.complex128)
            for phase_i in range(3):
                for phase_j in range(3):
                    if phases[phase_i] and phases[phase_j]:
                        Yseries[phase_i,phase_j] = \
                        Yseries_reduced[phases_reduced_indexes[phase_i],
                                        phases_reduced_indexes[phase_j]]
            Yshunt = np.array([[Baa,Bab,Bac],[Bab,Bbb,Bbc],[Bac,Bbc,Bcc]]) 
            self.list_Yseries.append(Yseries)
            self.list_Yshunt.append(Yshunt)
        ##NEW LINE ADDITION METHOD
        for line_ij in range(len(self.line_df)):
            bus_name_i = self.line_df.iloc[line_ij]['busA']
            bus_name_j = self.line_df.iloc[line_ij]['busB']
            bus_i_Yindex = 3*self.bus_df \
                    [self.bus_df['name']==bus_name_i]['number'].values[0]
            bus_j_Yindex = 3*self.bus_df\
                    [self.bus_df['name']==bus_name_j]['number'].values[0]
            Yseries = self.list_Yseries[line_ij]
            Yshunt = self.list_Yshunt[line_ij]
            #Diagonal elements
            self.Ynet[bus_i_Yindex+0:bus_i_Yindex+3,
                      bus_i_Yindex+0:bus_i_Yindex+3] =\
                self.Ynet[bus_i_Yindex+0:bus_i_Yindex+3,
                          bus_i_Yindex+0:bus_i_Yindex+3]+0.5*Yshunt+Yseries
            self.Ynet[bus_j_Yindex+0:bus_j_Yindex+3,
                      bus_j_Yindex+0:bus_j_Yindex+3] =\
                self.Ynet[bus_j_Yindex+0:bus_j_Yindex+3,
                          bus_j_Yindex+0:bus_j_Yindex+3]+0.5*Yshunt+Yseries
            #Off-diagonal elements
            self.Ynet[bus_i_Yindex+0:bus_i_Yindex+3,
                      bus_j_Yindex+0:bus_j_Yindex+3] =-Yseries
            self.Ynet[bus_j_Yindex+0:bus_j_Yindex+3,
                      bus_i_Yindex+0:bus_i_Yindex+3] =-Yseries
        #Add transformers to admittance matrix
            
        for trans_index in range(self.N_transformers):
            busA_name = self.transformer_df.iloc[trans_index]['busA']
            busB_name = self.transformer_df.iloc[trans_index]['busB']
            typeA = self.transformer_df.iloc[trans_index]['typeA']
            typeB = self.transformer_df.iloc[trans_index]['typeB']
            busA = self.bus_df[
                    self.bus_df['name']==busA_name]['number'].values[0]
            busB = self.bus_df[
                    self.bus_df['name']==busB_name]['number'].values[0]
            busA_Yindex = 3*busA
            busB_Yindex = 3*busB
            y_series = 1/self.transformer_df.iloc[trans_index]['Zseries']
            #NOTE: Small shunt impedance added to ensure invertibility of Y
            if np.abs(self.transformer_df.iloc[trans_index]['Zshunt']) == 0:
                y_shunt = 0
            else:
                y_shunt = 1/self.transformer_df.iloc[trans_index]['Zshunt']
            Yshunt = y_shunt*np.eye(3)
            #extra shunt impedances for convergence
            Ysmall = 1e-4*np.eye(3)*np.abs(np.real(y_series)) 
            #+ jnp.abs(jnp.imag(y_series))
            #Get Y bus matrix elements
            if typeA == 'wye-g' and typeB == 'wye-g':
                Y_AA = np.array([[y_series,0,0],\
                                 [0,y_series,0],\
                                 [0,0,y_series]])
                Y_BB = Y_AA
                Y_AB = -Y_AA
                Y_BA = -Y_AA
                #Yshunt_e = 0 #don't need extra shunt impedances if wye-g,wye-g
                #Yshunt_ee = 0
            elif (typeA == 'wye' and typeB == 'wye')\
                or (typeA == 'delta' and typeB == 'delta')\
                or (typeA == 'wye-g' and typeB == 'wye')\
                or (typeA == 'wye' and typeB == 'wye-g'):
                Y_AA = 1/3*np.array([[2*y_series,-y_series,-y_series],
                                     [-y_series,2*y_series,-y_series],
                                     [-y_series,-y_series,2*y_series]])\
                                        + Ysmall
                #Y_AA = 1/3*(3*y_series*jnp.eye(3) - y_series*jnp.ones([3,3]))
                Y_BB = Y_AA
                Y_AB = -Y_AA
                Y_BA = -Y_AA
            elif typeA == 'wye-g' and typeB == 'delta':
                Y_AA = np.array([[y_series,0,0],\
                                 [0,y_series,0],\
                                 [0,0,y_series]]) + Ysmall
                Y_BB = 1/3*np.array([[2*y_series,-y_series,-y_series],
                                     [-y_series,2*y_series,-y_series],
                                     [-y_series,-y_series,2*y_series]])+ Ysmall
                Y_AB = 1/np.sqrt(3)*np.array([[-y_series,y_series,0],
                                               [0,-y_series,y_series],
                                               [y_series,0,-y_series]])- Ysmall
                Y_BA = Y_AB.T
            elif typeA == 'delta' and typeB == 'wye-g':
                Y_AA = 1/3*np.array([[2*y_series,-y_series,-y_series],
                                     [-y_series,2*y_series,-y_series],
                                     [-y_series,-y_series,2*y_series]])+ Ysmall
                Y_BB = np.array([[y_series,0,0],\
                                 [0,y_series,0],\
                                 [0,0,y_series]]) + Ysmall
                Y_AB = 1/np.sqrt(3)*np.array([[-y_series,y_series,0],
                                               [0,-y_series,y_series],
                                               [y_series,0,-y_series]])- Ysmall

                Y_BA = Y_AB.T
            elif typeA == 'wye' and typeB == 'delta':
                Y_AA = 1/3*np.array([[2*y_series,-y_series,-y_series],
                                     [-y_series,2*y_series,-y_series],
                                     [-y_series,-y_series,2*y_series]])+ Ysmall
                Y_BB = Y_AA
                Y_AB = 1/np.sqrt(3)*np.array([[-y_series,y_series,0],
                                               [0,-y_series,y_series],
                                               [y_series,0,-y_series]])- Ysmall
                Y_BA = Y_AB.T
            else:# typeA == 'delta' and typeB == 'wye':
                Y_AA = 1/3*np.array([[2*y_series,-y_series,-y_series],
                                     [-y_series,2*y_series,-y_series],
                                     [-y_series,-y_series,2*y_series]])+ Ysmall
                Y_BB = Y_AA
                Y_AB = 1/np.sqrt(3)*np.array([[-y_series,y_series,0],
                                               [0,-y_series,y_series],
                                               [y_series,0,-y_series]])- Ysmall
                Y_BA = Y_AB.T
            #Edit Y matricies by turns ratio if included
            if 'kV_A' in self.transformer_df.columns and \
                'kV_B' in self.transformer_df.columns:
                A_i = np.eye(3)/(self.transformer_df.iloc[trans_index]['kV_A']
                            /self.transformer_df.iloc[trans_index]['kV_B'])
            else:
                A_i = np.eye(3)
            Y_AA = np.matmul(np.matmul(A_i,Y_AA),A_i.T)
            Y_AB = np.matmul(A_i,Y_AB)
            Y_BB = Y_BB
            Y_BA = np.matmul(Y_BA,A_i.T)

            #Diagonal elements
            self.Ynet[busA_Yindex+0:busA_Yindex+3,
                      busA_Yindex+0:busA_Yindex+3] = \
                self.Ynet[busA_Yindex+0:busA_Yindex+3,
                          busA_Yindex+0:busA_Yindex+3]+0.5*Yshunt+ Y_AA
            self.Ynet[busB_Yindex+0:busB_Yindex+3,
                      busB_Yindex+0:busB_Yindex+3] = \
                self.Ynet[busB_Yindex+0:busB_Yindex+3,
                          busB_Yindex+0:busB_Yindex+3]+0.5*Yshunt+ Y_BB 
            #Off-diagonal elements
            self.Ynet[busA_Yindex+0:busA_Yindex+3,
                      busB_Yindex+0:busB_Yindex+3] = Y_AB #- Yshunt_ee
            self.Ynet[busB_Yindex+0:busB_Yindex+3,
                      busA_Yindex+0:busA_Yindex+3] = Y_BA #- Yshunt_ee
        #Add capacitors to admittance matrix
        for cap_index in range(len(self.capacitor_df)):
            #Diagonal elements
            #print(cap_index)
            #print(self.capacitor_df)
            bus_name = self.capacitor_df.iloc[cap_index]['bus']
            #print(self.bus_df['name'])
            bus_Yindex = 3*self.bus_df \
                        [self.bus_df['name']==bus_name]['number'].values[0]
            #print(bus_name)
            #print(self.bus_df)
            connection = self.capacitor_df.iloc[cap_index]['connect']
            kVph = self.capacitor_df.iloc[cap_index]['kVln']*1e3
            Qa = self.capacitor_df.iloc[cap_index]['Qa']*1e3
            Qb = self.capacitor_df.iloc[cap_index]['Qb']*1e3
            Qc = self.capacitor_df.iloc[cap_index]['Qc']*1e3
            Zaa = 0
            Zbb = 0
            Zcc = 0
            Zab = 0
            Zac = 0
            Zbc = 0
            if connection == 'Y':
                if Qa != 0:
                    Zaa = -1j*(kVph**2)/Qa
                if Qb != 0:
                    Zbb = -1j*(kVph**2)/Qb
                if Qc != 0:
                    Zcc = -1j*(kVph**2)/Qc
            else:
                if Qa != 0:
                    Zab = -1j*(kVph**2)/Qa
                if Qb != 0:
                    Zac = -1j*(kVph**2)/Qb
                if Qc != 0:
                    Zbc = -1j*(kVph**2)/Qc
            Zmat = np.array([[Zaa,Zab,Zac],[Zab,Zbb,Zbc],[Zac,Zbc,Zcc]])
            phases = [Zaa!=0,Zbb!=0,Zcc!=0]
            phases_reduced_indexes = [0,int(Zaa!=0),int(Zaa!=0)+int(Zbb!=0)]
            #i.e. for reduced Y, phase indexes depend on which are present
            Zmat_reduced = Zmat[phases,:][:,phases]
            Ymat_reduced = np.linalg.inv(Zmat_reduced)
            Ymat = np.zeros([3,3],dtype=np.complex128)
            for phase_i in range(3):
                for phase_j in range(3):
                    if phases[phase_i] and phases[phase_j]:
                        Ymat[phase_i,phase_j] = \
                            Ymat_reduced[phases_reduced_indexes[phase_i],
                                         phases_reduced_indexes[phase_j]]
            # print(Ymat)
            self.Ynet[bus_Yindex+0:bus_Yindex+3,bus_Yindex+0:bus_Yindex+3] =\
                self.Ynet[bus_Yindex+0:bus_Yindex+3,bus_Yindex+0:bus_Yindex+3]\
                            + Ymat
            
            
        self.Y = self.Ynet[3:,3:]#Ynet excluding the z bus rows and columns
        self.Yns = self.Ynet[3:,0:3]
        self.Ysn = self.Ynet[0:3,3:]
        self.Yss = self.Ynet[0:3,0:3]
        self.Y_non_singular = self.Y + 1e-20*np.eye(self.Y.shape[0])
        #Set the Z bus matrix
        self.Z = np.linalg.inv(self.Y_non_singular)
        self.Znet = np.linalg.inv(self.Ynet + 1e-20*np.eye(self.Ynet.shape[0]))

    def setup_network_ieee13(self):
        """
        Set up the network as the unloaded IEEE 13 Bus Test Feeder

        """        
        self.N_buses = 13
        self.N_lines = 11
        self.N_phases = 3
        #Create buses dataframe
        bus_columns = ['name','number','load_type','connect',\
                       'Pa','Pb','Pc','Qa','Qb','Qc']
        bus_index = range(self.N_buses)
        self.bus_df = pd.DataFrame(index = bus_index,columns = bus_columns)
        self.bus_df.iloc[0]= \
                {'name':'650','number':0,
                 'v_base': self.Vslack_ph, 'load_type':'S', 'connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  0,'Qa':  0,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[1]= \
                {'name':'632','number':1, 
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  0,'Qa':  0,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[2]= \
                {'name':'645','number':2, 
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  0,'Pb':  170,'Pc':  0,'Qa':  0,'Qb':  125,'Qc':  0}
        self.bus_df.iloc[3]= \
                {'name':'646','number':3, 
                 'v_base': self.Vslack_ph, 'load_type':'Z', 'connect':'D',
                 'Pa':  0,'Pb':  230,'Pc':  0,'Qa':  0,'Qb':  132,'Qc':  0}
        self.bus_df.iloc[4]= \
                {'name':'633','number':4,  
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  0,'Qa':  0,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[5]= \
                {'name':'634','number':5,  
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  160,'Pb':  120,'Pc':  120,'Qa':  110,'Qb':  90,'Qc':  90}
        self.bus_df.iloc[6]= \
                {'name':'671','number':6,  
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'D',
                 'Pa':  385,'Pb':  385,'Pc':  385,'Qa':  220,'Qb':  220,'Qc':  220}
        self.bus_df.iloc[7]= \
                {'name':'680','number':7,  
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  0,'Qa':  0,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[8]= \
                {'name':'684','number':8,  
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  0,'Qa':  0,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[9]= \
                {'name':'611','number':9,  
                 'v_base': self.Vslack_ph, 'load_type':'I', 'connect':'Y',
                 'Pa':  0,'Pb':  0,'Pc':  170,'Qa':  0,'Qb':  0,'Qc':  80}
        self.bus_df.iloc[10]=\
                {'name':'652','number':10, 
                 'v_base': self.Vslack_ph, 'load_type':'Z', 'connect':'Y',
                 'Pa':  128,'Pb':  0,'Pc':  0,'Qa':  86,'Qb':  0,'Qc':  0}
        self.bus_df.iloc[11]=\
                {'name':'692','number':11, 
                 'v_base': self.Vslack_ph, 'load_type':'I', 'connect':'D',
                 'Pa':  0,'Pb':  0,'Pc':  170,'Qa':  0,'Qb':  0,'Qc':  151}
        self.bus_df.iloc[12]=\
                {'name':'675','number':12, 
                 'v_base': self.Vslack_ph, 'load_type':'PQ','connect':'Y',
                 'Pa':  485,'Pb':  68,'Pc':  290,'Qa':  190,'Qb':  60,'Qc':  212}
        #Create line configuration data frame
        line_config_col = ['name','Zaa','Zbb','Zcc','Zab','Zac','Zbc',
                           'Baa','Bbb','Bcc','Bab','Bac','Bbc']
        self.line_config_df = pd.DataFrame(
                    index = range(7),columns =line_config_col)
        self.line_config_df.iloc[0] = \
            {'name':'601',
             'Zaa':0.3465+1.0179j, 'Zbb':0.3375+1.0478j, 'Zcc':0.3414+1.0348j,\
             'Zab':0.1560+0.5017j, 'Zac':0.1580+0.4236j, 'Zbc':0.1535+0.3849j,\
             'Baa':       6.2998j, 'Bbb':       5.9597j, 'Bcc':       5.6386j,\
             'Bab':      -1.9958j, 'Bac':      -1.2595j, 'Bbc':      -0.7417j}
        self.line_config_df.iloc[1] = \
        {'name':'602',
           'Zaa':0.7526+1.1814j, 'Zbb':0.7475+1.1983j, 'Zcc':0.7436+1.2112j,\
           'Zab':0.1580+0.4236j, 'Zac':0.1560+0.5017j, 'Zbc':0.1535+0.3849j,\
           'Baa':       5.6990j, 'Bbb':       5.1795j, 'Bcc':       5.4246j,\
           'Bab':      -1.0817j, 'Bac':      -1.6905j, 'Bbc':      -0.6588j}
        self.line_config_df.iloc[2] = \
        {'name':'603',
           'Zaa':0,              'Zbb':1.3294+1.3471j, 'Zcc':1.3238+1.3569j,\
           'Zab':0,              'Zac':0,              'Zbc':0.2066+0.4591j,\
           'Baa':0,              'Bbb':       4.7097j, 'Bcc':       4.6658j,\
           'Bab':0,              'Bac':0,              'Bbc':      -0.8999j}
        self.line_config_df.iloc[3] = \
        {'name':'604',
           'Zaa':1.3238+1.3569j, 'Zbb':0,              'Zcc':1.3294+1.3471j,\
           'Zab':0,              'Zac':0.2066+0.4591j, 'Zbc':0,\
           'Baa':       4.6658j, 'Bbb':0,              'Bcc':       4.7097j,\
           'Bab':0,              'Bac':      -0.8999j, 'Bbc':0}
        self.line_config_df.iloc[4] = \
        {'name':'605',
           'Zaa':0,              'Zbb':0,              'Zcc':1.3292+1.3475j,\
           'Zab':0,              'Zac':0,              'Zbc':0,\
           'Baa':0,              'Bbb':0,              'Bcc':       4.5193j,\
           'Bab':0,              'Bac':0,              'Bbc':0}
        self.line_config_df.iloc[5] = \
        {'name':'606',
           'Zaa':0.7982+0.4463j, 'Zbb':0.7891+0.4041j, 'Zcc':0.7982+0.4463j,\
           'Zab':0.3192+0.0328j, 'Zac':0.2849-0.0143j, 'Zbc':0.3192+0.0328j,\
           'Baa':      96.8897j, 'Bbb':      96.8897j, 'Bcc':      96.8897j,\
           'Bab':0,              'Bac':0,              'Bbc':0}
        self.line_config_df.iloc[6] = \
        {'name':'607',
           'Zaa':1.3425+0.5124j, 'Zbb':0,              'Zcc':0,\
           'Zab':0,              'Zac':0,              'Zbc':0,\
           'Baa':      88.9912j, 'Bbb':0,              'Bcc':0,\
           'Bab':0,              'Bac':0,              'Bbc':0}        
        #Create line information data frame
        line_info_col = ['busA','busB','config','length',
                         'Z_conv_factor','B_conv_factor'] 
            #Z_conv_factor = ft/mile, B_conv_factor 1e-6*ft/mile
        self.line_info_df = pd.DataFrame(index=range(10),columns=line_info_col)
        self.line_info_df.iloc[0] = \
        {'busA':'632','busB':'645','length': 500,'config':'603',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[1] = \
        {'busA':'632','busB':'633','length': 500,'config':'602',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[2] = \
        {'busA':'645','busB':'646','length': 300,'config':'603',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[3] = \
        {'busA':'650','busB':'632','length':2000,'config':'601',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[4] = \
        {'busA':'684','busB':'652','length': 800,'config':'607',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[5] = \
        {'busA':'632','busB':'671','length':2000,'config':'601',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[6] = \
        {'busA':'671','busB':'684','length': 300,'config':'604',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[7] = \
        {'busA':'671','busB':'680','length':1000,'config':'601',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[8] = \
        {'busA':'684','busB':'611','length': 300,'config':'605',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile
        self.line_info_df.iloc[9] = \
        {'busA':'692','busB':'675','length': 500,'config':'606',
         'Z_conv_factor':1/(5280),'B_conv_factor':1e-6/(5280)} #5280 ft/mile        
        #Create line data frame
        line_columns = ['busA','busB','Zaa','Zbb','Zcc','Zab','Zac','Zbc',\
                        'Baa','Bbb','Bcc','Bab','Bac','Bbc']
        self.line_df = pd.DataFrame(columns = line_columns)
        for i in range(len(self.line_info_df)):
            line_info_i = self.line_info_df.iloc[i]
            busA_i = line_info_i['busA']
            busB_i = line_info_i['busB']
            Zaa_i = (self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zaa'].values[0]*\
                    line_info_i['Z_conv_factor']*line_info_i['length'])
            Zbb_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zbb'].values[0]*\
                line_info_i['Z_conv_factor']*line_info_i['length']
            Zcc_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zcc'].values[0]*\
                line_info_i['Z_conv_factor']*line_info_i['length']
            Zab_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zab'].values[0]*\
                line_info_i['Z_conv_factor']*line_info_i['length']
            Zac_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zac'].values[0]*\
                line_info_i['Z_conv_factor']*line_info_i['length']
            Zbc_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Zbc'].values[0]*\
                line_info_i['Z_conv_factor']*line_info_i['length']
            Baa_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Baa'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            Bbb_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Bbb'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            Bcc_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Bcc'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            Bab_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Bab'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            Bac_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Bac'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            Bbc_i = self.line_config_df[self.line_config_df['name']
                ==line_info_i['config']]['Bbc'].values[0]*\
                line_info_i['B_conv_factor']*line_info_i['length']
            #self.line_df = self.line_df._append({'busA':busA_i,'busB':busB_i,
            #                'Zaa':Zaa_i,'Zbb':Zbb_i,'Zcc':Zcc_i,'Zab':Zab_i,
            #                'Zac':Zac_i,'Zbc':Zbc_i,\
            #                'Baa':Baa_i,'Bbb':Bbb_i,'Bcc':Bcc_i,'Bab':Bab_i,
            #                'Bac':Bac_i,'Bbc':Bbc_i},ignore_index=True)
            self.line_df = pd.concat([self.line_df, pd.DataFrame({'busA': busA_i, 'busB': busB_i,
                                                                  'Zaa': Zaa_i, 'Zbb': Zbb_i, 'Zcc': Zcc_i,
                                                                  'Zab': Zab_i,
                                                                  'Zac': Zac_i, 'Zbc': Zbc_i,
                                                                  'Baa': Baa_i, 'Bbb': Bbb_i, 'Bcc': Bcc_i,
                                                                  'Bab': Bab_i,
                                                                  'Bac': Bac_i, 'Bbc': Bbc_i}, index=[0])], axis=0,
                                     ignore_index=True)
        #Add the switch (low impedance) between buses 671 and 692
        Zswitch = 1e-6+0j
        # self.line_df = self.line_df.append({'busA':'671','busB':'692',
        #                 'Zaa':Zswitch,'Zbb':Zswitch,'Zcc':Zswitch,'Zab':0,
        #                 'Zac':0,'Zbc':0,\
        #                 'Baa':0,'Bbb':0,'Bcc':0,'Bab':0,'Bac':0,'Bbc':0},
        #                 ignore_index=True)
        self.line_df = pd.concat([self.line_df, pd.DataFrame({'busA': '671', 'busB': '692',
                                                              'Zaa': Zswitch, 'Zbb': Zswitch, 'Zcc': Zswitch, 'Zab': 0,
                                                              'Zac': 0, 'Zbc': 0,
                                                              'Baa': 0, 'Bbb': 0, 'Bcc': 0, 'Bab': 0, 'Bac': 0,
                                                              'Bbc': 0}, index=[0])], axis=0, ignore_index=True)
        #Add Transformer XFM-1 between buses 633 and 634  
        #Y-G to Y-G transformer - therefore diagonal Y matrix 
        #500kVA, 4.16kV/0.48kV, R=1.1%, X=2%
        #impedance on the primary side:
        #Zohms_pri = (4.16e3)**2/(500e3)*(0.011+0.02j)
        
        #self.line_df = self.line_df._append({'busA':'633','busB':'634',
        #                    'Zaa':0.381+0.692j,'Zbb':0.381+0.692j,
        #                    'Zcc':0.381+0.692j,'Zab':0,'Zac':0,'Zbc':0,\
        #                    'Baa':0,'Bbb':0,'Bcc':0,'Bab':0,'Bac':0,'Bbc':0},
        #                    ignore_index=True)           
        
        #Create transformer data frame
        #Types: 'wye-g', 'wye', 'delta'
        transformer_columns =['busA','busB','typeA','typeB','Zseries','Zshunt']
        self.transformer_df = pd.DataFrame(columns = transformer_columns)
        # self.transformer_df = self.transformer_df.append({'busA':'633',
        #                                                   'busB':'634',
        #                                                   'typeA':'wye-g',
        #                                                   'typeB':'wye-g',
        #                                                 'Zseries':0.381+0.692j,
        #                                                   'Zshunt':0},
        #                                                     ignore_index=True)
        self.transformer_df = pd.concat([self.transformer_df, pd.DataFrame({'busA': '633', 'busB': '634',
                                                                            'typeA': 'wye-g', 'typeB': 'wye-g',
                                                                            'Zseries': 0.381 + 0.692j,
                                                                            'Zshunt': 0}, index=[0])], axis=0,
                                        ignore_index=True)
        
        capacitor_columns = ['name','number','bus','kVln','connect',
                             'Qa','Qb','Qc']
        self.capacitor_df = pd.DataFrame(columns = capacitor_columns)
        # self.capacitor_df = self.capacitor_df.append({'name': 'cap2',
        #                                                'number': 0,
        #                                                'bus': '675',
        #                                                'kVln': 2.4,
        #                                                'connect': 'Y',
        #                                                'Qa': 200,
        #                                                'Qb': 200,
        #                                                'Qc': 200},
        #                                               ignore_index=True)
        self.capacitor_df = pd.concat([self.capacitor_df, pd.DataFrame({'name': 'cap2', 'number': 0, 'bus': '675',
                                                                        'kVln': 2.4, 'connect': 'Y', 'Qa': 200,
                                                                        'Qb': 200, 'Qc': 200}, index=[0])], axis=0,
                                      ignore_index=True)
        # self.capacitor_df = self.capacitor_df.append({'name': 'cap2',
        #                                                'number': 1,
        #                                                'bus': '611',
        #                                                'kVln': 2.4,
        #                                                'connect': 'Y',
        #                                                'Qa': 0,
        #                                                'Qb': 0,
        #                                                'Qc': 100},
        #                                               ignore_index=True)
        self.capacitor_df = pd.concat([self.capacitor_df, pd.DataFrame({'name': 'cap2', 'number': 1, 'bus': '611',
                                                                        'kVln': 2.4, 'connect': 'Y', 'Qa': 0,
                                                                        'Qb': 0, 'Qc': 100}, index=[0])], axis=0,
                                      ignore_index=True)

    def get_zbus_pf_inps_from_bus_df(self):
        """
        Prepares input arrays for Z-Bus PF.
        MOVED load splitting logic here to avoid DataFrame access inside JIT.
        """
        # 1. First calc flat S_loads (Complex power)
        # Note: Indexing starts from 0 in output array, but corresponds to bus index i
        # buses are offset by 3 phases.
        
        N_total_phases = self.Y.shape[0]
        S_loads = np.zeros(N_total_phases, dtype=np.complex128)
        
        # We start from bus 1 (index 1) because bus 0 is slack
        # phases index mapping: bus_i -> (bus_i-1)*3 to (bus_i-1)*3+2
        
        # Vectorized extraction from DataFrame
        # Pa, Pb, Pc, Qa, Qb, Qc columns excluding slack bus (row 0)
        pa = self.bus_df['Pa'].iloc[1:].values.astype(float) * 1e3
        pb = self.bus_df['Pb'].iloc[1:].values.astype(float) * 1e3
        pc = self.bus_df['Pc'].iloc[1:].values.astype(float) * 1e3
        qa = self.bus_df['Qa'].iloc[1:].values.astype(float) * 1e3
        qb = self.bus_df['Qb'].iloc[1:].values.astype(float) * 1e3
        qc = self.bus_df['Qc'].iloc[1:].values.astype(float) * 1e3
        
        # Interleave into S_loads
        # S_loads structure: [Sa1, Sb1, Sc1, Sa2, Sb2, Sc2, ...]
        S_loads[0::3] = pa + 1j * qa
        S_loads[1::3] = pb + 1j * qb
        S_loads[2::3] = pc + 1j * qc
        
        S_loads = np.nan_to_num(S_loads)
        
        # 2. Split into Wye and Delta arrays based on 'connect' column
        # Initialize output arrays
        S_PQ_wye = np.zeros_like(S_loads)
        S_PQ_del = np.zeros_like(S_loads)
        
        connect = self.bus_df['connect'].iloc[1:].values # Skip slack
        
        # Mask for Y and D connections
        is_wye = (connect == 'Y')
        is_delta = (connect == 'D')
        
        # Since S_loads is flat (phases interleaved), we need to broadcast masks
        # Mask shape (N_bus,). S_loads shape (N_bus*3,)
        # Repeat each mask element 3 times: [T, T, T, F, F, F, ...]
        is_wye_flat = np.repeat(is_wye, 3)
        is_delta_flat = np.repeat(is_delta, 3)
        
        # Assign values
        np.putmask(S_PQ_wye, is_wye_flat, S_loads)
        np.putmask(S_PQ_del, is_delta_flat, S_loads)
        
        # Convert to JAX arrays
        return jnp.array(S_loads), jnp.array(S_PQ_wye), jnp.array(S_PQ_del)

    def zbus_pf(self, S_loads, S_PQ_wye, S_PQ_del, ret_conv=False):
        """
        Optimized Z-bus power flow (Corrected for Data Alignment).
        Identical math to original loop, just vectorized.
        """
        # Constants
        n_phases_total = self.Y.shape[0]
        n_buses = n_phases_total // 3
        
        # --- 1. Initialization (Iter 0) ---
        aaa = jnp.exp(1j * jnp.pi * 2 / 3)
        # Sequence: [1, aaa**2, aaa] -> [A, B, C]
        vs_pattern = jnp.array([1, aaa**2, aaa]) * self.Vslack_ph
        # Initial Voltage (Flat Start) - matches v[0] in original
        vs_initial = jnp.tile(vs_pattern, n_buses)
        
        # Pre-calculate No-load voltage vector (V0)
        # v0 = -Z * Yns * Vs_slack
        v0 = jnp.matmul(-self.Z, jnp.matmul(self.Yns, vs_pattern))
        
        # Helper: Safe division
        # Here we use safe_div to achieve the same: if den ~ 0, return 0.
        def safe_div(num, den):
            return jnp.where(jnp.abs(den) > 1e-6, num / den, 0j)

        # Vectorized Current Calculation
        def calc_current_injections(v_curr):
            # 1. Wye Loads: I = -conj(S / V)
            i_wye = -jnp.conj(safe_div(S_PQ_wye, v_curr))

            # 2. Delta Loads
            # Reshape inputs to (N_bus, 3)
            v_reshaped = v_curr.reshape(-1, 3)
            va, vb, vc = v_reshaped[:, 0], v_reshaped[:, 1], v_reshaped[:, 2]
            
            # Line-to-line voltages
            v_ab = va - vb
            v_bc = vb - vc
            v_ca = vc - va
            
            # Reshape Powers (assuming S_PQ_del is flattened [Sab, Sbc, Sca...])
            s_del_reshaped = S_PQ_del.reshape(-1, 3)
            s_ab, s_bc, s_ca = s_del_reshaped[:, 0], s_del_reshaped[:, 1], s_del_reshaped[:, 2]
            
            # Branch Currents
            i_L_ab = -jnp.conj(safe_div(s_ab, v_ab))
            i_L_bc = -jnp.conj(safe_div(s_bc, v_bc))
            i_L_ca = -jnp.conj(safe_div(s_ca, v_ca))
            
            # Node Injections (KCL)
            # Checked against original logic: Matches exactly.
            i_del_a = i_L_ab - i_L_ca
            i_del_b = i_L_bc - i_L_ab
            i_del_c = i_L_ca - i_L_bc
            
            # Flatten back
            i_del = jnp.stack([i_del_a, i_del_b, i_del_c], axis=1).flatten()
            
            return i_wye + i_del

        # Calculate Initial Current (i_PQ[0])
        i_pq_init = calc_current_injections(vs_initial)
        
        # Calculate Initial Metrics (dv[0], di[0])
        # In original: dv[0] = sum(abs(v[0])), di[0] = sum(abs(i[0]))
        dv_init = jnp.sum(jnp.abs(vs_initial))
        di_init = jnp.sum(jnp.abs(i_pq_init))

        # --- 2. Iteration Loop (k=1 to N_iter-1) ---
        
        def step_fn(carry, _):
            v_prev, i_pq_prev = carry
            
            # v[k] update
            v_new = jnp.matmul(self.Z, i_pq_prev) + v0
            
            # i[k] update (using v[k])
            i_pq_new = calc_current_injections(v_new)
            
            # Metrics
            dv_step = jnp.sum(jnp.abs(v_new - v_prev))
            di_step = jnp.sum(jnp.abs(i_pq_new - i_pq_prev))
            
            new_carry = (v_new, i_pq_new)
            output = (v_new, i_pq_new, dv_step, di_step)
            return new_carry, output

        # Only run N_iter - 1 steps to match Python range(1, N)
        scan_length = self.N_iter - 1
        
        init_carry = (vs_initial, i_pq_init)
        
        # Run Scan
        _, (v_calc, i_calc, dv_calc, di_calc) = jax.lax.scan(
            step_fn, init_carry, None, length=scan_length
        )
        
        # --- 3. Reconstruct History (Align with Original Shapes) ---
        # Stack Initial State (Index 0) with Calculated States (Indices 1..N-1)
        
        # Reshape initial scalars/vectors to match stack dimensions
        v_full = jnp.vstack([vs_initial[None, :], v_calc])
        i_pq_full = jnp.vstack([i_pq_init[None, :], i_calc])
        
        dv_full = jnp.concatenate([jnp.array([dv_init]), dv_calc])
        di_full = jnp.concatenate([jnp.array([di_init]), di_calc])
        
        # Return Slack Voltage vector (3,) as originally expected
        vs_out = vs_pattern 
        
        if ret_conv:
            # Convergence check on the last step
            tol = 1e-3
            conv_mask = (jnp.abs(dv_full[-1]) < tol) & (jnp.abs(di_full[-1]) < tol)
            return v_full, vs_out, dv_full, di_full, i_pq_full, conv_mask
        else:
            return v_full, vs_out, dv_full, di_full, i_pq_full

    def load_zbus_pf_results_to_bus_df(self, v, vs, dv, di, i_PQ, S_PQ_wye, S_PQ_del):

        #Results
        self.i_PQ_iter = i_PQ
        self.v_iter = v
        self.dv_iter = dv
        self.di_iter = di
        k = self.N_iter - 1 #last iteration
        self.i_PQ_res = i_PQ[k,:] #current injections
        self.i_slack_res = jnp.matmul(self.Ysn,v[k,:]) \
                               + jnp.matmul(self.Yss, vs)
        self.v_res = v[k,:]
        self.v_net_res = jnp.concatenate((vs,self.v_res))
        self.i_net_res = jnp.concatenate((self.i_slack_res,self.i_PQ_res))
        self.S_net_res = self.v_net_res*jnp.conj(self.i_net_res)/1e3
        self.S_PQloads_wye_res = S_PQ_wye/1e3
        self.S_PQloads_del_res = S_PQ_del/1e3
        #Create the bus results data frame
        res_bus_columns = ['name','number','load_type','connect',
                           'Sa','Sb','Sc','Va','Vb','Vc','Ia','Ib','Ic']
        self.res_bus_df = pd.DataFrame(index = range(self.N_buses),
                                       columns = res_bus_columns)
        self.res_bus_df= pd.DataFrame({'name':self.bus_df['name'],
                                       'number':self.bus_df['number'],
                                       'load_type':self.bus_df['load_type'],
                                       'connect':self.bus_df['connect'],
                                       'Sa':self.S_net_res[0::3],
                                       'Sb':self.S_net_res[1::3],
                                       'Sc':self.S_net_res[2::3],
                                       'Va':self.v_net_res[0::3],
                                       'Vb':self.v_net_res[1::3],
                                       'Vc':self.v_net_res[2::3],
                                       'Ia':self.i_net_res[0::3],
                                       'Ib':self.i_net_res[1::3],
                                       'Ic':self.i_net_res[2::3]})     


if __name__ == "__main__":
    '''
    The following content is for 1) init env, 2) send action to env, and 3) update env, which are core to a RL task.
    '''
    # initialise the network (environment)
    network = Network_3ph()
    network.setup_network_ieee13()

    # set power injections at buses (send actions to env). The bus_df indices need to be >= 1, because bus 0 is the slack bus
    network.bus_df.loc[[5, 8, 10], 'Pa'] = 400 # 0--400
    network.bus_df.loc[[5, 8, 10], 'Qa'] = 200 # 0--200

    # update environment (env step)
    S_loads, S_PQ_wye, S_PQ_del = network.get_zbus_pf_inps_from_bus_df()
    zbuf_pf_fn = jax.jit(network.zbus_pf)  # JIT compile the zbus_pf function
    v, vs, dv, di, i_PQ = zbuf_pf_fn(S_loads, S_PQ_wye, S_PQ_del)
    network.load_zbus_pf_results_to_bus_df(v, vs, dv, di, i_PQ, S_PQ_wye, S_PQ_del)

    '''
    The following content is for visualisation and analysis of the results.
    '''
    ### get the voltage
    v = jnp.abs(network.v_res)
    non_zero_index = jnp.nonzero(v)[0]
    v = v[non_zero_index]
    v = v / network.Vslack_ph  # normalise
    print('Voltage at buses:', v)
    # make a strip plot of the voltage for all buses
    plt.figure()
    plt.plot(v, 'o')
    plt.title('Voltage at buses')
    plt.xlabel('Bus number')
    plt.ylabel('Voltage (pu)')
    plt.grid(True)
    # save the figure to the parent folder of the script
    import os
    path = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(path, 'voltage_at_buses_jax.png'))